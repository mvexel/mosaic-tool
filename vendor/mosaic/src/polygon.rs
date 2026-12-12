//! The area of an extract: a box or a polygon.
//!
//! A polygon decides which points it contains the way `osmium extract`
//! decides, so the two give the same extract to the node. That is an
//! even-odd test over the segments of every ring, in integer coordinates,
//! with these rules from osmium:
//!
//! - A point outside the envelope of the outer rings is outside.
//! - A point equal to a vertex is inside.
//! - A segment counts if one end is above the point and the other is not,
//!   in latitude. It flips the result if the point is west of it. For a
//!   segment whose first end is the higher, a point on it is not west of
//!   it; for the other direction it is. Outer rings run counter-clockwise
//!   and inner rings clockwise, so the direction of a segment is known.
//! - osmium keeps the segments in bands of latitude, and a segment that
//!   starts one band or more below the envelope falls in no band. It never
//!   counts. Only an inner ring that leaves the envelope has such segments.
//!
//! An extract skips the tiles that no point of the area can be in. Across a
//! tile with no line of the boundary in it, the result is the same at every
//! point in the envelope. The boundary is the segments, the edges of the
//! envelope, and, for a ring that is not closed, the lines west from its
//! two ends.
//!
//! Rings are read from osmium's `.poly` format or from GeoJSON (a Polygon,
//! a MultiPolygon, a Feature with one of them, or a FeatureCollection whose
//! first feature has one). Both readers follow osmium's: a `.poly` ring is
//! closed if it is open, a GeoJSON ring is taken as it is, and the
//! orientation of a ring is fixed with the shoelace sum in floating point.

use crate::tile::BBox;
use anyhow::{bail, Context, Result};
use std::path::Path;

/// A segment from (x1, y1) to (x2, y2), in units of 10⁻⁷ degree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seg {
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
}

/// A rectangle in units of 10⁻⁷ degree, inclusive on all sides. It may
/// reach beyond the valid range of coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
}

impl Rect {
    pub fn of_bbox(b: &BBox) -> Rect {
        Rect {
            x0: b.min_lon as i64,
            y0: b.min_lat as i64,
            x1: b.max_lon as i64,
            y1: b.max_lat as i64,
        }
    }
}

/// How a rectangle lies with respect to an area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    /// No point of the rectangle is in the area.
    Outside,
    /// Every point of the rectangle is in the area.
    Inside,
    /// Some points may be in the area and some not.
    Partial,
}

const MAX_LON: i32 = 1_800_000_000;
const MAX_LAT: i32 = 900_000_000;

/// osmium's `Location::valid`.
fn valid(x: i32, y: i32) -> bool {
    (-MAX_LON..=MAX_LON).contains(&x) && (-MAX_LAT..=MAX_LAT).contains(&y)
}

/// osmium's conversion of degrees to integer coordinates: round half away
/// from zero.
fn fix(d: f64) -> i32 {
    (d * 1e7).round() as i32
}

pub struct Polygon {
    /// The segments of the rings that osmium tests.
    segs: Vec<Seg>,
    /// Where the result of `contains` can change in the envelope: the
    /// segments, and lines west from the ends of open rings.
    bound: Vec<Seg>,
    env: BBox,
    /// Segments by band of latitude, as osmium keeps them: a segment is in
    /// every band its latitude range meets.
    bands: Vec<Vec<Seg>>,
    dy: i64,
}

/// A ring as read, outer or inner, before its orientation is fixed.
struct Ring {
    inner: bool,
    pts: Vec<(i32, i32)>,
}

impl Polygon {
    /// Build from rings in file order. As in osmium, inner rings before the
    /// first outer ring are dropped, and the envelope is that of the outer
    /// rings.
    fn new(rings: Vec<Ring>) -> Result<Polygon> {
        let mut all = Vec::new();
        let mut env = BBox::EMPTY;
        let mut seen_outer = false;
        for r in &rings {
            if r.inner && !seen_outer {
                continue;
            }
            if !r.inner {
                seen_outer = true;
                for &(x, y) in &r.pts {
                    env.add(x, y);
                }
            }
            for w in r.pts.windows(2) {
                all.push(Seg {
                    x1: w[0].0,
                    y1: w[0].1,
                    x2: w[1].0,
                    y2: w[1].1,
                });
            }
        }
        if env.is_empty() {
            bail!("polygon without an outer ring");
        }
        // Bands of latitude, ten segments to a band, at most 10 000.
        let nb = (all.len() as i64 / 10).clamp(1, 10_000);
        let span = env.max_lat as i64 - env.min_lat as i64;
        let dy = ((span + nb - 1) / nb).max(1);
        let mut bands = vec![Vec::new(); nb as usize + 1];
        let last = bands.len() as i64 - 1;
        let mut segs = Vec::new();
        for s in &all {
            let (lo, hi) = (s.y1.min(s.y2) as i64, s.y1.max(s.y2) as i64);
            // osmium divides with truncation and takes the first band as
            // unsigned. A segment that starts a band or more below the
            // envelope gets a huge first band and is in no band, so it
            // never counts. Only an inner ring can reach there.
            let b0 = (lo - env.min_lat as i64) / dy;
            if b0 < 0 {
                continue;
            }
            let b1 = ((hi - env.min_lat as i64) / dy).min(last);
            for b in b0.min(last)..=b1 {
                bands[b as usize].push(*s);
            }
            segs.push(*s);
        }
        let bound = boundary(&segs, &env);
        Ok(Polygon {
            segs,
            bound,
            env,
            bands,
            dy,
        })
    }

    pub fn envelope(&self) -> BBox {
        self.env
    }

    pub fn segment_count(&self) -> usize {
        self.segs.len()
    }

    /// Whether the point is in the polygon, decided as osmium decides it.
    pub fn contains(&self, x: i32, y: i32) -> bool {
        if !valid(x, y) || !self.env.contains(x, y) {
            return false;
        }
        let b = ((y as i64 - self.env.min_lat as i64) / self.dy) as usize;
        let mut inside = false;
        for s in &self.bands[b.min(self.bands.len() - 1)] {
            if (s.x1 == x && s.y1 == y) || (s.x2 == x && s.y2 == y) {
                return true;
            }
            if (s.y2 > y) != (s.y1 > y) {
                let ax = s.x1 as i64 - s.x2 as i64;
                let ay = s.y1 as i64 - s.y2 as i64;
                let tx = x as i64 - s.x2 as i64;
                let ty = y as i64 - s.y2 as i64;
                let comp = tx * ay < ax * ty;
                if (ay > 0) == comp {
                    inside = !inside;
                }
            }
        }
        inside
    }

    /// Indices of the lines of the boundary in `from` that meet the
    /// rectangle (all lines if `from` is `None`), appended to `out`.
    pub fn segments_meeting(&self, r: &Rect, from: Option<&[u32]>, out: &mut Vec<u32>) {
        let meets = |i: u32| seg_meets_rect(&self.bound[i as usize], r);
        match from {
            Some(f) => out.extend(f.iter().copied().filter(|&i| meets(i))),
            None => out.extend((0..self.bound.len() as u32).filter(|&i| meets(i))),
        }
    }

    /// How the rectangle lies, given the lines of the boundary that meet it.
    pub fn cover(&self, r: &Rect, meeting: &[u32]) -> Cover {
        if !meeting.is_empty() {
            return Cover::Partial;
        }
        // No boundary in the rectangle: the even-odd result is the same at
        // all its points in the envelope, and no point outside the
        // envelope is in the area. One point in both decides.
        let e = Rect::of_bbox(&self.env);
        let (x0, y0) = (r.x0.max(e.x0), r.y0.max(e.y0));
        if x0 > r.x1.min(e.x1) || y0 > r.y1.min(e.y1) || !self.contains(x0 as i32, y0 as i32) {
            Cover::Outside
        } else if r.x0 >= e.x0 && r.y0 >= e.y0 && r.x1 <= e.x1 && r.y1 <= e.y1 {
            // The envelope holds valid points only.
            Cover::Inside
        } else {
            Cover::Partial
        }
    }

    /// Read a polygon from a `.poly` file or a GeoJSON file. As in osmium,
    /// the suffix `.poly` means the first, and `.json` or `.geojson` the
    /// second. For other names the format is taken from the first character
    /// that is not white space.
    pub fn read(path: &Path) -> Result<Polygon> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let what = || format!("polygon file {}", path.display());
        let name = path.to_string_lossy();
        // osmium's JSON reader skips a byte order mark.
        let json = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let is_json = if name.ends_with(".poly") {
            false
        } else {
            name.ends_with(".json")
                || name.ends_with(".geojson")
                || json.trim_start().starts_with('{')
        };
        if is_json {
            Polygon::from_geojson(json).with_context(what)
        } else {
            Polygon::from_poly(&text).with_context(what)
        }
    }

    /// osmium's reader of the `.poly` format: a name line, then rings (a
    /// header line, `!` first for an inner ring, coordinate lines, `END`),
    /// then `END`. Further sections like it may follow, and may have no
    /// rings. Empty lines are skipped. `END` must be the whole line.
    pub fn from_poly(text: &str) -> Result<Polygon> {
        let lines: Vec<&str> = text
            .split('\n')
            .filter(|l| !l.is_empty())
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .collect();
        if lines.is_empty() {
            bail!("empty file");
        }
        let is_end = |l: &str| l == "END";
        let mut rings = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            // The name of the section.
            i += 1;
            loop {
                let Some(&l) = lines.get(i) else {
                    bail!("line {i}: expected END for end of (multi)polygon");
                };
                if is_end(l) {
                    i += 1;
                    // osmium checks the first section only.
                    if i == 2 {
                        bail!("line {i}: need at least one ring in (multi)polygon");
                    }
                    break;
                }
                let inner = l.starts_with('!');
                i += 1;
                let mut pts: Vec<(i32, i32)> = Vec::new();
                loop {
                    let Some(&l) = lines.get(i) else {
                        bail!("line {i}: expected coordinates or END to end the ring");
                    };
                    i += 1;
                    if is_end(l) {
                        break;
                    }
                    let mut it = l.split_whitespace().map(str::parse::<f64>);
                    let (Some(Ok(lon)), Some(Ok(lat))) = (it.next(), it.next()) else {
                        bail!("line {i}: expected coordinates or END to end the ring");
                    };
                    let p = (fix(lon), fix(lat));
                    if !lon.is_finite() || !lat.is_finite() || !valid(p.0, p.1) {
                        bail!("line {i}: invalid location ({lon}, {lat})");
                    }
                    pts.push(p);
                }
                if pts.len() < 3 {
                    bail!("line {i}: expected at least three lines with coordinates");
                }
                if pts.first() != pts.last() {
                    pts.push(pts[0]);
                }
                // The orientation is taken from the integer coordinates.
                let area = double_area(pts.iter().map(|&(x, y)| (x as f64 / 1e7, y as f64 / 1e7)));
                if (area > 0.0) == inner {
                    pts.reverse();
                }
                rings.push(Ring { inner, pts });
            }
        }
        Polygon::new(rings)
    }

    /// osmium's reader of GeoJSON. The first ring of each polygon is outer,
    /// the others inner. Rings are not closed if they are open.
    pub fn from_geojson(text: &str) -> Result<Polygon> {
        let v = json::parse(text)?;
        let geom = match v.get_str("type")? {
            "Polygon" | "MultiPolygon" => &v,
            "Feature" => feature_geometry(&v)?,
            "FeatureCollection" => {
                let Some(json::Value::Array(fs)) = v.get("features") else {
                    bail!("expected 'features' array");
                };
                let Some(f) = fs.first() else {
                    bail!("features array must contain at least one polygon");
                };
                if f.get_str("type")? != "Feature" {
                    bail!("expected 'type' value to be 'Feature'");
                }
                feature_geometry(f)?
            }
            "" => bail!("expected 'type' with the value Feature, FeatureCollection, Polygon or MultiPolygon"),
            t => bail!("unsupported 'type' {t:?}"),
        };
        let Some(coords) = geom.get("coordinates") else {
            bail!("geometry without 'coordinates'");
        };
        let mut rings = Vec::new();
        if geom.get_str("type")? == "Polygon" {
            geojson_rings(coords, &mut rings)?;
        } else {
            let json::Value::Array(polys) = coords else {
                bail!("MultiPolygon coordinates must be an array");
            };
            if polys.is_empty() {
                bail!("MultiPolygon without polygons");
            }
            for p in polys {
                geojson_rings(p, &mut rings)?;
            }
        }
        Polygon::new(rings)
    }
}

fn feature_geometry(f: &json::Value) -> Result<&json::Value> {
    let Some(g) = f.get("geometry") else {
        bail!("feature without 'geometry'");
    };
    match g.get_str("type")? {
        "Polygon" | "MultiPolygon" => Ok(g),
        t => bail!("expected Polygon or MultiPolygon geometry, not {t:?}"),
    }
}

fn geojson_rings(v: &json::Value, rings: &mut Vec<Ring>) -> Result<()> {
    let json::Value::Array(rs) = v else {
        bail!("polygon must be an array");
    };
    if rs.is_empty() {
        bail!("polygon without rings");
    }
    for (k, r) in rs.iter().enumerate() {
        let json::Value::Array(ps) = r else {
            bail!("ring must be an array");
        };
        if ps.len() < 3 {
            bail!("ring must contain at least three coordinate pairs");
        }
        let mut deg = Vec::with_capacity(ps.len());
        for p in ps {
            let json::Value::Array(c) = p else {
                bail!("coordinates must be an array");
            };
            if c.len() != 2 {
                bail!("coordinates array must have exactly two elements");
            }
            let (json::Value::Number(x), json::Value::Number(y)) = (&c[0], &c[1]) else {
                bail!("coordinates array must contain numbers");
            };
            deg.push((*x, *y));
        }
        let inner = k > 0;
        // The orientation is taken from the coordinates as given.
        if (double_area(deg.iter().copied()) > 0.0) == inner {
            deg.reverse();
        }
        let mut pts = Vec::with_capacity(deg.len());
        for (x, y) in deg {
            let p = (fix(x), fix(y));
            if !x.is_finite() || !y.is_finite() || !valid(p.0, p.1) {
                bail!("invalid location ({x}, {y})");
            }
            pts.push(p);
        }
        rings.push(Ring { inner, pts });
    }
    Ok(())
}

/// Twice the signed area of a ring by the shoelace sum, without the segment
/// from the last point back to the first, as osmium computes it. Positive
/// for a counter-clockwise ring.
fn double_area(pts: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut total = 0.0;
    let mut prev: Option<(f64, f64)> = None;
    for cur in pts {
        if let Some(p) = prev {
            total += (p.0 * cur.1) - (cur.0 * p.1);
        }
        prev = Some(cur);
    }
    total
}

/// The lines across which the even-odd result of the segments changes,
/// within the envelope. A segment flips the result for the points west of
/// it, within its range of latitude. Where an even number of segments end
/// at a point, as in a closed ring, the flips at the latitude of that point
/// cancel. Where an odd number end, as at the ends of an open ring or of a
/// segment osmium leaves out, the result changes along the line west from
/// the point. So the boundary is the segments and those lines.
fn boundary(segs: &[Seg], env: &BBox) -> Vec<Seg> {
    let mut odd = std::collections::HashSet::new();
    for s in segs {
        for p in [(s.x1, s.y1), (s.x2, s.y2)] {
            if !odd.remove(&p) {
                odd.insert(p);
            }
        }
    }
    let mut ends: Vec<(i32, i32)> = odd.into_iter().collect();
    ends.sort_unstable();
    let mut out = segs.to_vec();
    for (x, y) in ends {
        if x >= env.min_lon && y >= env.min_lat && y <= env.max_lat {
            out.push(Seg {
                x1: env.min_lon,
                y1: y,
                x2: x,
                y2: y,
            });
        }
    }
    out
}

/// Whether a closed segment meets a closed rectangle: their boxes overlap
/// and the corners of the rectangle are not all strictly on one side of
/// the segment's line.
fn seg_meets_rect(s: &Seg, r: &Rect) -> bool {
    let (sx0, sx1) = (s.x1.min(s.x2) as i64, s.x1.max(s.x2) as i64);
    let (sy0, sy1) = (s.y1.min(s.y2) as i64, s.y1.max(s.y2) as i64);
    if sx1 < r.x0 || sx0 > r.x1 || sy1 < r.y0 || sy0 > r.y1 {
        return false;
    }
    let dx = (s.x2 as i64 - s.x1 as i64) as i128;
    let dy = (s.y2 as i64 - s.y1 as i64) as i128;
    let side = |cx: i64, cy: i64| {
        let d = dx * (cy - s.y1 as i64) as i128 - dy * (cx - s.x1 as i64) as i128;
        d.signum()
    };
    let c = [
        side(r.x0, r.y0),
        side(r.x1, r.y0),
        side(r.x0, r.y1),
        side(r.x1, r.y1),
    ];
    !(c.iter().all(|&v| v > 0) || c.iter().all(|&v| v < 0))
}

/// osmium's `--bbox`: four coordinates separated by commas, in the exact
/// decimal reading of `parse_coordinate`. The box is that of the corners;
/// a corner out of range is left out, as osmium's `Box::extend` does.
pub fn parse_bbox(s: &str) -> Result<BBox> {
    let c: Vec<&str> = s.split(',').collect();
    if c.len() != 4 {
        bail!("need exactly four coordinates in --bbox");
    }
    let mut b = BBox::EMPTY;
    for k in [0, 2] {
        let (x, y) = (parse_coordinate(c[k])?, parse_coordinate(c[k + 1])?);
        if valid(x, y) {
            b.add(x, y);
        }
    }
    if b.is_empty() {
        bail!("invalid bounding box in --bbox; the format is LONG1,LAT1,LONG2,LAT2");
    }
    Ok(b)
}

/// osmium's `string_to_location_coordinate`: degrees as decimal text to
/// units of 10⁻⁷ degree, without floating point. Up to ten digits before
/// the point, eight after it count, and an exponent may follow. The eighth
/// decimal rounds half away from zero.
pub fn parse_coordinate(s: &str) -> Result<i32> {
    let b = s.as_bytes();
    let at = |i: usize| b.get(i).copied().unwrap_or(0);
    let digit = |i: usize| at(i).is_ascii_digit();
    let bad = || anyhow::anyhow!("wrong format for coordinate: {s:?}");
    let (mut i, mut result, mut scale) = (0, 0i64, 8i64);
    let sign = if at(0) == b'-' {
        i += 1;
        -1
    } else {
        1
    };
    if at(i) != b'.' {
        if !digit(i) {
            return Err(bad());
        }
        let mut max_digits = 11;
        while digit(i) && max_digits > 0 {
            result = result * 10 + (at(i) - b'0') as i64;
            i += 1;
            max_digits -= 1;
        }
        if max_digits == 0 {
            return Err(bad());
        }
    } else if !digit(i + 1) {
        return Err(bad());
    }
    if at(i) == b'.' {
        i += 1;
        while scale > 0 && digit(i) {
            result = result * 10 + (at(i) - b'0') as i64;
            scale -= 1;
            i += 1;
        }
        let mut max_digits = 20;
        while digit(i) && max_digits > 0 {
            i += 1;
            max_digits -= 1;
        }
        if max_digits == 0 {
            return Err(bad());
        }
    }
    if at(i) == b'e' || at(i) == b'E' {
        i += 1;
        let esign = if at(i) == b'-' {
            i += 1;
            -1
        } else {
            1
        };
        if !digit(i) {
            return Err(bad());
        }
        let (mut e, mut max_digits) = (0i64, 6);
        while digit(i) && max_digits > 0 {
            e = e * 10 + (at(i) - b'0') as i64;
            i += 1;
            max_digits -= 1;
        }
        if max_digits == 0 {
            return Err(bad());
        }
        scale += e * esign;
    }
    while scale < 0 && result > 0 {
        result /= 10;
        scale += 1;
    }
    while scale > 0 && result != 0 {
        result = result.checked_mul(10).ok_or_else(bad)?;
        scale -= 1;
    }
    let result = (result + 5) / 10 * sign;
    if i != b.len() {
        bail!("characters after coordinate: {:?}", &s[i..]);
    }
    i32::try_from(result).map_err(|_| bad())
}

/// The area of an extract.
pub enum Area {
    Box(BBox),
    Polygon(Polygon),
}

impl Area {
    /// The box that holds the area.
    pub fn envelope(&self) -> BBox {
        match self {
            Area::Box(b) => *b,
            Area::Polygon(p) => p.envelope(),
        }
    }

    #[inline]
    pub fn contains(&self, x: i32, y: i32) -> bool {
        match self {
            Area::Box(b) => valid(x, y) && b.contains(x, y),
            Area::Polygon(p) => p.contains(x, y),
        }
    }

    /// How a rectangle lies. For a polygon, `from` narrows the segments to
    /// test to those that meet a rectangle holding this one, and `out`
    /// receives those that meet this one.
    pub fn cover(&self, r: &Rect, from: Option<&[u32]>, out: &mut Vec<u32>) -> Cover {
        out.clear();
        match self {
            Area::Box(b) => {
                let e = Rect::of_bbox(b);
                if r.x1 < e.x0 || r.x0 > e.x1 || r.y1 < e.y0 || r.y0 > e.y1 {
                    Cover::Outside
                } else if r.x0 >= e.x0 && r.x1 <= e.x1 && r.y0 >= e.y0 && r.y1 <= e.y1 {
                    // A box given by the user may reach beyond the valid
                    // range; points there are never in the area.
                    if r.x0 < -MAX_LON as i64
                        || r.y0 < -MAX_LAT as i64
                        || r.x1 > MAX_LON as i64
                        || r.y1 > MAX_LAT as i64
                    {
                        Cover::Partial
                    } else {
                        Cover::Inside
                    }
                } else {
                    Cover::Partial
                }
            }
            Area::Polygon(p) => {
                let e = Rect::of_bbox(&p.env);
                if r.x1 < e.x0 || r.x0 > e.x1 || r.y1 < e.y0 || r.y0 > e.y1 {
                    return Cover::Outside;
                }
                p.segments_meeting(r, from, out);
                p.cover(r, out)
            }
        }
    }
}

/// A small JSON reader, enough for GeoJSON polygons.
mod json {
    use anyhow::{bail, Result};

    #[derive(Debug, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<Value>),
        Object(Vec<(String, Value)>),
    }

    impl Value {
        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                // Of names given twice, the last counts, as in osmium.
                Value::Object(kv) => kv.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        /// The string value of `key`; empty if there is none.
        pub fn get_str(&self, key: &str) -> Result<&str> {
            match self.get(key) {
                None => Ok(""),
                Some(Value::String(s)) => Ok(s),
                Some(_) => bail!("value for name '{key}' must be a string"),
            }
        }
    }

    pub fn parse(text: &str) -> Result<Value> {
        let mut p = Parser {
            s: text.as_bytes(),
            i: 0,
        };
        let v = p.value(0)?;
        p.ws();
        if p.i != p.s.len() {
            bail!("JSON: trailing characters at byte {}", p.i);
        }
        Ok(v)
    }

    struct Parser<'a> {
        s: &'a [u8],
        i: usize,
    }

    impl Parser<'_> {
        fn ws(&mut self) {
            while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            }
        }

        fn eat(&mut self, c: u8) -> Result<()> {
            self.ws();
            if self.s.get(self.i) != Some(&c) {
                bail!("JSON: expected '{}' at byte {}", c as char, self.i);
            }
            self.i += 1;
            Ok(())
        }

        fn lit(&mut self, w: &str, v: Value) -> Result<Value> {
            if self.s[self.i..].starts_with(w.as_bytes()) {
                self.i += w.len();
                Ok(v)
            } else {
                bail!("JSON: unexpected character at byte {}", self.i)
            }
        }

        fn value(&mut self, depth: usize) -> Result<Value> {
            if depth > 64 {
                bail!("JSON: nested too deeply");
            }
            self.ws();
            match self.s.get(self.i) {
                None => bail!("JSON: unexpected end"),
                Some(b'{') => {
                    self.i += 1;
                    let mut kv = Vec::new();
                    self.ws();
                    if self.s.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(Value::Object(kv));
                    }
                    loop {
                        self.ws();
                        let k = self.string()?;
                        self.eat(b':')?;
                        kv.push((k, self.value(depth + 1)?));
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                return Ok(Value::Object(kv));
                            }
                            _ => bail!("JSON: expected ',' or '}}' at byte {}", self.i),
                        }
                    }
                }
                Some(b'[') => {
                    self.i += 1;
                    let mut a = Vec::new();
                    self.ws();
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(Value::Array(a));
                    }
                    loop {
                        a.push(self.value(depth + 1)?);
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                return Ok(Value::Array(a));
                            }
                            _ => bail!("JSON: expected ',' or ']' at byte {}", self.i),
                        }
                    }
                }
                Some(b'"') => Ok(Value::String(self.string()?)),
                Some(b't') => self.lit("true", Value::Bool(true)),
                Some(b'f') => self.lit("false", Value::Bool(false)),
                Some(b'n') => self.lit("null", Value::Null),
                Some(_) => {
                    let start = self.i;
                    while self.i < self.s.len()
                        && matches!(
                            self.s[self.i],
                            b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
                        )
                    {
                        self.i += 1;
                    }
                    let t = std::str::from_utf8(&self.s[start..self.i])?;
                    match t.parse::<f64>() {
                        Ok(d) if is_number(t.as_bytes()) && d.is_finite() => Ok(Value::Number(d)),
                        _ => bail!("JSON: bad number {t:?} at byte {start}"),
                    }
                }
            }
        }

        fn string(&mut self) -> Result<String> {
            if self.s.get(self.i) != Some(&b'"') {
                bail!("JSON: expected a string at byte {}", self.i);
            }
            self.i += 1;
            let mut out: Vec<u8> = Vec::new();
            loop {
                let Some(&c) = self.s.get(self.i) else {
                    bail!("JSON: unterminated string");
                };
                self.i += 1;
                match c {
                    b'"' => return Ok(String::from_utf8(out)?),
                    b'\\' => {
                        let Some(&e) = self.s.get(self.i) else {
                            bail!("JSON: unterminated string");
                        };
                        self.i += 1;
                        match e {
                            b'"' | b'\\' | b'/' => out.push(e),
                            b'b' => out.push(8),
                            b'f' => out.push(12),
                            b'n' => out.push(b'\n'),
                            b'r' => out.push(b'\r'),
                            b't' => out.push(b'\t'),
                            b'u' => {
                                let h = self
                                    .s
                                    .get(self.i..self.i + 4)
                                    .and_then(|h| std::str::from_utf8(h).ok())
                                    .and_then(|h| u32::from_str_radix(h, 16).ok());
                                let Some(h) = h else {
                                    bail!("JSON: bad \\u escape at byte {}", self.i);
                                };
                                self.i += 4;
                                // Names and types are ASCII; anything else
                                // becomes the replacement character.
                                let ch = char::from_u32(h).unwrap_or('\u{fffd}');
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            _ => bail!("JSON: bad escape at byte {}", self.i),
                        }
                    }
                    0..0x20 => bail!("JSON: control character in string at byte {}", self.i - 1),
                    _ => out.push(c),
                }
            }
        }
    }

    /// A number by the JSON grammar: `-? (0 | [1-9][0-9]*) (.[0-9]+)?
    /// ([eE][+-]?[0-9]+)?`.
    fn is_number(t: &[u8]) -> bool {
        let digits = |i: usize| t[i..].iter().take_while(|c| c.is_ascii_digit()).count();
        let mut i = usize::from(t.first() == Some(&b'-'));
        match t.get(i) {
            Some(b'0') => i += 1,
            Some(b'1'..=b'9') => i += digits(i),
            _ => return false,
        }
        if t.get(i) == Some(&b'.') {
            let n = digits(i + 1);
            if n == 0 {
                return false;
            }
            i += 1 + n;
        }
        if matches!(t.get(i), Some(b'e' | b'E')) {
            i += 1;
            if matches!(t.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
            let n = digits(i);
            if n == 0 {
                return false;
            }
            i += n;
        }
        i == t.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test osmium makes, over every segment, without bands.
    fn brute(p: &Polygon, x: i32, y: i32) -> bool {
        if !valid(x, y) || !p.env.contains(x, y) {
            return false;
        }
        let mut inside = false;
        for s in &p.segs {
            if (s.x1 == x && s.y1 == y) || (s.x2 == x && s.y2 == y) {
                return true;
            }
            if (s.y2 > y) != (s.y1 > y) {
                let (ax, ay) = (s.x1 as i64 - s.x2 as i64, s.y1 as i64 - s.y2 as i64);
                let (tx, ty) = (x as i64 - s.x2 as i64, y as i64 - s.y2 as i64);
                if (ay > 0) == (tx * ay < ax * ty) {
                    inside = !inside;
                }
            }
        }
        inside
    }

    const SQUARE_WITH_HOLE: &str = "test\n1\n 0 0\n 1 0\n 1 1\n 0 1\nEND\n!2\n 0.25 0.25\n 0.25 0.75\n 0.75 0.75\n 0.75 0.25\nEND\nEND\n";

    #[test]
    fn poly_square_with_hole() {
        let p = Polygon::from_poly(SQUARE_WITH_HOLE).unwrap();
        assert_eq!(p.segment_count(), 8);
        assert!(p.contains(1_000_000, 1_000_000));
        assert!(!p.contains(5_000_000, 5_000_000));
        assert!(!p.contains(-1, 5_000_000));
        // Vertices are inside, of the hole too.
        assert!(p.contains(0, 0));
        assert!(p.contains(2_500_000, 2_500_000));
    }

    /// Points on edges: in or out by the direction of the segment, as in
    /// osmium. The outer ring runs counter-clockwise: the west edge goes
    /// down, the east edge up.
    #[test]
    fn edges_follow_osmium() {
        let p = Polygon::from_poly(SQUARE_WITH_HOLE).unwrap();
        // West edge, first end higher: the point is not west of it, and
        // the east edge flips it: inside.
        assert!(p.contains(0, 5_000_000));
        // East edge, first end lower: the point counts as west of it.
        assert!(p.contains(10_000_000, 5_000_000));
        // South and north edges are horizontal and never count; the point
        // on the south edge has the east edge east of it: inside. On the
        // north edge the east edge's upper end is not above: outside.
        assert!(p.contains(5_000_000, 0));
        assert!(!p.contains(5_000_000, 10_000_000));
        for x in (-2..=12).map(|v| v * 1_000_000) {
            for y in (-2..=12).map(|v| v * 1_000_000) {
                assert_eq!(p.contains(x, y), brute(&p, x, y), "{x} {y}");
            }
        }
    }

    #[test]
    fn orientation_is_normalised() {
        // The same square given clockwise.
        let cw = "t\n1\n 0 0\n 0 1\n 1 1\n 1 0\nEND\nEND\n";
        let ccw = "t\n1\n 0 0\n 1 0\n 1 1\n 0 1\nEND\nEND\n";
        let (a, b) = (
            Polygon::from_poly(cw).unwrap(),
            Polygon::from_poly(ccw).unwrap(),
        );
        for x in (-1..=11).map(|v| v * 1_000_000) {
            for y in (-1..=11).map(|v| v * 1_000_000) {
                assert_eq!(a.contains(x, y), b.contains(x, y), "{x} {y}");
            }
        }
    }

    #[test]
    fn geojson_forms_agree_with_poly() {
        let poly = Polygon::from_poly(SQUARE_WITH_HOLE).unwrap();
        let rings = "[[[0,0],[1,0],[1,1],[0,1],[0,0]],[[0.25,0.25],[0.75,0.25],[0.75,0.75],[0.25,0.75],[0.25,0.25]]]";
        for text in [
            format!(r#"{{"type":"Polygon","coordinates":{rings}}}"#),
            format!(r#"{{"type":"MultiPolygon","coordinates":[{rings}]}}"#),
            format!(
                r#"{{"type":"Feature","properties":{{"name":"a \"b\" é"}},"geometry":{{"type":"Polygon","coordinates":{rings}}}}}"#
            ),
            format!(
                r#"{{"type":"FeatureCollection","features":[{{"type":"Feature","geometry":{{"type":"MultiPolygon","coordinates":[{rings}]}}}},{{"type":"Feature","geometry":null}}]}}"#
            ),
        ] {
            let g = Polygon::from_geojson(&text).unwrap();
            for x in (-1..=11).map(|v| v * 1_000_000) {
                for y in (-1..=11).map(|v| v * 1_000_000) {
                    assert_eq!(g.contains(x, y), poly.contains(x, y), "{text} {x} {y}");
                }
            }
        }
        assert!(Polygon::from_geojson(r#"{"type":"Point","coordinates":[0,0]}"#).is_err());
        assert!(Polygon::from_geojson(r#"{"type":"FeatureCollection","features":[]}"#).is_err());
    }

    #[test]
    fn multipolygon_sections_and_bands() {
        // Two sections, and enough vertices for many bands.
        let mut t = String::from("a\n1\n");
        let n = 400;
        for i in 0..n {
            let a = i as f64 / n as f64 * std::f64::consts::TAU;
            t += &format!(" {:.7} {:.7}\n", 10.0 + 3.0 * a.cos(), 50.0 + 2.0 * a.sin());
        }
        t += "END\n!2\n 10 50\n 10.5 50\n 10.5 50.5\nEND\nEND\nb\n1\n 20 50\n 21 50\n 21 51\nEND\nEND\n";
        let p = Polygon::from_poly(&t).unwrap();
        assert!(p.bands.len() > 10);
        let mut s = 0x1234_5678u64;
        for _ in 0..20_000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = 60_000_000 + ((s >> 33) % 160_000_000) as i32;
            let y = 470_000_000 + ((s >> 13) % 50_000_000) as i32;
            assert_eq!(p.contains(x, y), brute(&p, x, y), "{x} {y}");
        }
        // Every vertex.
        for sg in &p.segs {
            assert!(p.contains(sg.x1, sg.y1));
        }
    }

    #[test]
    fn cover_of_rectangles() {
        let a = Area::Polygon(Polygon::from_poly(SQUARE_WITH_HOLE).unwrap());
        let mut out = Vec::new();
        let r = |x0: i64, y0: i64, x1: i64, y1: i64| Rect { x0, y0, x1, y1 };
        assert_eq!(a.cover(&r(1, 1, 100, 100), None, &mut out), Cover::Inside);
        assert_eq!(
            a.cover(
                &r(3_000_000, 3_000_000, 4_000_000, 4_000_000),
                None,
                &mut out
            ),
            Cover::Outside
        );
        assert_eq!(a.cover(&r(-5, -5, 5, 5), None, &mut out), Cover::Partial);
        assert_eq!(
            a.cover(&r(20_000_000, 0, 30_000_000, 5), None, &mut out),
            Cover::Outside
        );
        // A rectangle that holds the whole polygon.
        assert_eq!(
            a.cover(
                &r(-50_000_000, -50_000_000, 50_000_000, 50_000_000),
                None,
                &mut out
            ),
            Cover::Partial
        );
        // Diagonal segment passing by a corner without touching it.
        let tri = Area::Polygon(Polygon::from_poly("t\n1\n 0 0\n 1 0\n 0 1\nEND\nEND\n").unwrap());
        assert_eq!(
            tri.cover(
                &r(5_000_001, 5_000_001, 6_000_000, 6_000_000),
                None,
                &mut out
            ),
            Cover::Outside
        );
        assert_eq!(
            tri.cover(
                &r(5_000_000, 5_000_000, 6_000_000, 6_000_000),
                None,
                &mut out
            ),
            Cover::Partial
        );
    }

    /// Random rings, open and closed, in either direction, with holes that
    /// leave the envelope and enough segments for several bands. Where
    /// `cover` says a rectangle is inside or outside, every point of it
    /// agrees.
    #[test]
    fn cover_agrees_with_points() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n) as i64
        };
        let mut out = Vec::new();
        let (mut decided, mut open) = (0, 0);
        for case in 0..400 {
            let mut rings = Vec::new();
            for k in 0..1 + next(3) {
                let inner = k > 0 && next(2) == 0;
                let n = 3 + next(if case % 3 == 0 { 40 } else { 6 });
                let dy = if inner { -next(30) as i32 } else { 0 };
                let mut pts: Vec<(i32, i32)> = (0..n)
                    .map(|_| (next(41) as i32, next(41) as i32 + dy))
                    .collect();
                if next(3) > 0 {
                    pts.push(pts[0]);
                } else {
                    open += 1;
                }
                rings.push(Ring { inner, pts });
            }
            let Ok(p) = Polygon::new(rings) else {
                continue;
            };
            for x in -3..45 {
                for y in -33..45 {
                    assert_eq!(p.contains(x, y), brute(&p, x, y), "case {case}: {x} {y}");
                }
            }
            let a = Area::Polygon(p);
            for _ in 0..300 {
                let (x0, y0) = (next(52) - 6, next(80) - 34);
                let r = Rect {
                    x0,
                    y0,
                    x1: x0 + next(14),
                    y1: y0 + next(14),
                };
                let c = a.cover(&r, None, &mut out);
                if c == Cover::Partial {
                    continue;
                }
                decided += 1;
                for x in r.x0..=r.x1 {
                    for y in r.y0..=r.y1 {
                        assert_eq!(
                            a.contains(x as i32, y as i32),
                            c == Cover::Inside,
                            "case {case}: {r:?} is {c:?}, but not at {x} {y}"
                        );
                    }
                }
            }
        }
        assert!(decided > 10_000 && open > 100, "{decided} {open}");
    }

    /// Points on grids, decided by `osmium extract -s simple` 1.19.1 with
    /// the polygon given: one bit per point, row by row from the south
    /// west. The grids hold vertices and points on edges. The cases are an
    /// open GeoJSON ring, an edge wider than 2³¹ units, and holes that
    /// reach below the envelope by more and by less than one band.
    #[test]
    fn points_as_osmium_decides() {
        #[allow(clippy::type_complexity)]
        let cases: &[(&str, bool, (i32, i32, i32, i32, i32, i32), &str)] = &[
        // square_hole: 218 of 625 points
        (
            "t\n1\n 0 0\n 1 0\n 1 1\n 0 1\nEND\n!2\n 0.25 0.25\n 0.25 0.75\n 0.75 0.75\n 0.75 0.25\nEND\nEND\n",
            false,
            (-2500000, -2500000, 625000, 625000, 25, 25),
            "00000000000000000000000000ffff01feff03fcff07f8ff0ff0011fe0033ec0077c800ff8001ff0013ee0037cc007f8800ff0ff1fe0ff3fc0ff7f80ffff0001000100000000000000000000000000",
        ),
        // open_diagonal: 274 of 625 points
        (
            "{\"type\":\"Polygon\",\"coordinates\":[[[0,0],[1,0],[1,1],[0.5,1]]]}",
            true,
            (-2500000, -2500000, 625000, 625000, 25, 25),
            "00000000000000000000000000ffff01feff03fcff07f8ff0ff0ff1fe0ff3fc0ff7f80ffff00ffff01feff03fcff07f8ff0ff0ff1fe0ff3fc0ff7f80ffff0000010100000000000000000000000000",
        ),
        // open_ends_inside: 202 of 625 points
        (
            "{\"type\":\"Polygon\",\"coordinates\":[[[0.5,0],[1,1],[0,1],[0,0.5]]]}",
            true,
            (-2500000, -2500000, 625000, 625000, 25, 25),
            "00000000000000000000000000ff0100fe0300fc0f00f81f00f07f00e0ff00c0ff0380ff0700ff1f00fe3f00fcff00f8ff01f0ff07e0ff0fc0ff3f80ff7f0001000100000000000000000000000000",
        ),
        // wide_edge: 597 of 2009 points
        (
            "wide\n1\n -179 38\n 179 42\n -111.5 45\nEND\nEND\n",
            false,
            (-1800000000, 360000000, 75000000, 2500000, 49, 41),
            "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001c0000000000f80100000000e01f00000000c0ff0100000080ff1f00000000feff01000000fcff1f000000f8ffff010000e0ffff0f0000c0ffffff000080ffffff0f0000ffffffff0000fcffffff0f00f8ffffffff00f0ffffffff0fc0ffffffffff80ffffffff3f00ffffffff0f00fcffffff0300f8ffff7f0000f0ffff1f0000c0ffff07000080ffff01000000ff7f00000000fc0f00000000f80300000000f0000000000000000000000000000000000000000000000000000000000000000000000000",
        ),
        // hole_band_below: 274 of 625 points
        (
            "h\n1\n 0 0\n 1 0\n 1 1\n 0 1\nEND\n!2\n 0.25 0.5\n 0.5 -1.25\n 0.75 0.5\nEND\nEND\n",
            false,
            (-2500000, -2500000, 625000, 625000, 25, 25),
            "00000000000000000000000000ffff01feff03fcff07f8ff0ff0ff1fe0ff3fc0ff7f80ffff00ffff01feff03fcff07f8ff0ff0ff1fe0ff3fc0ff7f80ffff0001000100000000000000000000000000",
        ),
        // hole_part_band_below: 230 of 625 points
        (
            "h\n1\n 0 0\n 1 0\n 1 1\n 0 1\nEND\n!2\n 0.25 0.5\n 0.5 -0.5\n 0.75 0.5\nEND\nEND\n",
            false,
            (-2500000, -2500000, 625000, 625000, 25, 25),
            "000000000000000000000000007ffc017ef003fce007f8c10ff0831fe0033ec0077c800ff800ffff01feff03fcff07f8ff0ff0ff1fe0ff3fc0ff7f80ffff0001000100000000000000000000000000",
        ),
        // bands_hole_below: 797 of 1681 points
        (
            "c\n1\n 1.0000000 0.5000000\n 0.9938442 0.5782172\n 0.9755283 0.6545085\n 0.9455033 0.7269952\n 0.9045085 0.7938926\n 0.8535534 0.8535534\n 0.7938926 0.9045085\n 0.7269952 0.9455033\n 0.6545085 0.9755283\n 0.5782172 0.9938442\n 0.5000000 1.0000000\n 0.4217828 0.9938442\n 0.3454915 0.9755283\n 0.2730048 0.9455033\n 0.2061074 0.9045085\n 0.1464466 0.8535534\n 0.0954915 0.7938926\n 0.0544967 0.7269952\n 0.0244717 0.6545085\n 0.0061558 0.5782172\n 0.0000000 0.5000000\n 0.0061558 0.4217828\n 0.0244717 0.3454915\n 0.0544967 0.2730048\n 0.0954915 0.2061074\n 0.1464466 0.1464466\n 0.2061074 0.0954915\n 0.2730048 0.0544967\n 0.3454915 0.0244717\n 0.4217828 0.0061558\n 0.5000000 0.0000000\n 0.5782172 0.0061558\n 0.6545085 0.0244717\n 0.7269952 0.0544967\n 0.7938926 0.0954915\n 0.8535534 0.1464466\n 0.9045085 0.2061074\n 0.9455033 0.2730048\n 0.9755283 0.3454915\n 0.9938442 0.4217828\nEND\n!2\n 0.4 0.6\n 0.5 -0.3\n 0.6 0.6\nEND\nEND\n",
            false,
            (-1250000, -1250000, 312500, 312500, 41, 41),
            "000000000000000000000000000000000000000000000001000000f07f000000f8ff030000fcff1f0000fcff7f0000fcffff0100fcffff0700fcffff1f00f8ffff3f00f8ffffff00f0ffffff01f0ffffff07e0ffffff0fc0ffffff1f80ffffff3f00ffffff7f00ffffffff01fcffffff01f8ffffff03f0ffffff07e0ffffff0fc0ffffff1f00ffffff1f00feffff3f00f8ffff3f00f0ffff7f00c0ffff7f0000ffff7f0000fcff7f0000f0ff7f000080ff3f000000fc1f00000000010000000000000000000000000000000000000000000000",
        ),
        // bands_hole_part_below: 718 of 1681 points
        (
            "c\n1\n 1.0000000 0.5000000\n 0.9938442 0.5782172\n 0.9755283 0.6545085\n 0.9455033 0.7269952\n 0.9045085 0.7938926\n 0.8535534 0.8535534\n 0.7938926 0.9045085\n 0.7269952 0.9455033\n 0.6545085 0.9755283\n 0.5782172 0.9938442\n 0.5000000 1.0000000\n 0.4217828 0.9938442\n 0.3454915 0.9755283\n 0.2730048 0.9455033\n 0.2061074 0.9045085\n 0.1464466 0.8535534\n 0.0954915 0.7938926\n 0.0544967 0.7269952\n 0.0244717 0.6545085\n 0.0061558 0.5782172\n 0.0000000 0.5000000\n 0.0061558 0.4217828\n 0.0244717 0.3454915\n 0.0544967 0.2730048\n 0.0954915 0.2061074\n 0.1464466 0.1464466\n 0.2061074 0.0954915\n 0.2730048 0.0544967\n 0.3454915 0.0244717\n 0.4217828 0.0061558\n 0.5000000 0.0000000\n 0.5782172 0.0061558\n 0.6545085 0.0244717\n 0.7269952 0.0544967\n 0.7938926 0.0954915\n 0.8535534 0.1464466\n 0.9045085 0.2061074\n 0.9455033 0.2730048\n 0.9755283 0.3454915\n 0.9938442 0.4217828\nEND\n!2\n 0.4 0.6\n 0.5 -0.2\n 0.6 0.6\nEND\nEND\n",
            false,
            (-1250000, -1250000, 312500, 312500, 41, 41),
            "000000000000000000000000000000000000000000000001000000f07d000000f8f1030000fce31f0000fcc77f0000fc8fff0100fc1fff0700fc3ffe1f00f87ffc3f00f8fff8ff00f0ffe0ff01f0ffc1ff07e0ff83ff0fc0ff07ff1f80ff0ffe3f00ff1ffc7f00ff3ff8ff01fc7ff0ff01f87fc0ff03f0ff80ff07e0ffffff0fc0ffffff1f00ffffff1f00feffff3f00f8ffff3f00f0ffff7f00c0ffff7f0000ffff7f0000fcff7f0000f0ff7f000080ff3f000000fc1f00000000010000000000000000000000000000000000000000000000",
        ),
        ];
        for (text, geojson, (x0, y0, sx, sy, nx, ny), bits) in cases {
            let p = if *geojson {
                Polygon::from_geojson(text).unwrap()
            } else {
                Polygon::from_poly(text).unwrap()
            };
            let bits: Vec<u8> = (0..bits.len() / 2)
                .map(|i| u8::from_str_radix(&bits[2 * i..2 * i + 2], 16).unwrap())
                .collect();
            let mut differ = Vec::new();
            for j in 0..*ny {
                for i in 0..*nx {
                    let k = (j * nx + i) as usize;
                    let want = bits[k / 8] >> (k % 8) & 1 == 1;
                    // i * sx passes 2^31 in the grid of the wide edge.
                    let (x, y) = ((*x0 as i64 + i as i64 * *sx as i64) as i32, y0 + j * sy);
                    if p.contains(x, y) != want {
                        differ.push((x, y, want));
                    }
                }
            }
            assert!(differ.is_empty(), "{text:?}: {differ:?}");
        }
    }

    /// An edge wider than 2³¹ units, 214.7°, crosses rectangles too.
    #[test]
    fn long_edges_meet_rectangles() {
        let p = Polygon::from_poly("wide\n1\n -179 38\n 179 42\n -111.5 45\nEND\nEND\n").unwrap();
        let a = Area::Polygon(p);
        let mut out = Vec::new();
        // The long edge runs through (0, 40); the area lies north of it.
        for x in [-1_000_000_000i64, 0, 1_000_000_000] {
            let y = 380_000_000 + (x + 1_790_000_000) * 40_000_000 / 3_580_000_000;
            let r = Rect {
                x0: x - 1_000,
                y0: y - 1_000,
                x1: x + 1_000,
                y1: y + 1_000,
            };
            assert_eq!(a.cover(&r, None, &mut out), Cover::Partial, "{x}");
            assert!(a.contains(x as i32, y as i32 + 1_000));
            assert!(!a.contains(x as i32, y as i32 - 1_000));
        }
    }

    #[test]
    fn bbox_as_osmium_reads_it() {
        // 40.75629125 × 10⁷ is 407562912.49999994 in floating point.
        let b = parse_bbox("-111.90,40.75,-111.88,40.75629125").unwrap();
        assert_eq!(
            (b.min_lon, b.min_lat, b.max_lon, b.max_lat),
            (-1_119_000_000, 407_500_000, -1_118_800_000, 407_562_913)
        );
        // Corners in either order.
        assert_eq!(
            parse_bbox("-111.88,40.77,-111.90,40.75").unwrap(),
            parse_bbox("-111.90,40.75,-111.88,40.77").unwrap()
        );
        // A corner out of range is left out.
        let b = parse_bbox("-200,40.75,-111.88,40.77").unwrap();
        assert_eq!(
            (b.min_lon, b.min_lat, b.max_lon, b.max_lat),
            (-1_118_800_000, 407_700_000, -1_118_800_000, 407_700_000)
        );
        for t in [
            "-200,40,200,40",
            "1,2,3",
            "1,2,3,4,",
            " 1,2,3,4",
            "1,2,3,4x",
        ] {
            assert!(parse_bbox(t).is_err(), "{t}");
        }
        for (t, v) in [
            ("0", 0),
            ("-0.00000005", -1),
            ("0.00000005", 1),
            ("0.00000004999", 0),
            ("180.000000049", 1_800_000_000),
            ("1.5e1", 150_000_000),
            ("1E-7", 1),
            ("-.5", -5_000_000),
            ("5.", 50_000_000),
        ] {
            assert_eq!(parse_coordinate(t).unwrap(), v, "{t}");
        }
        for t in [
            "",
            "-",
            ".",
            "+1",
            "1x",
            " 1",
            "12345678901",
            "1e",
            "1e123456",
            "300",
        ] {
            assert!(parse_coordinate(t).is_err(), "{t}");
        }
    }

    /// Files that osmium reads and refuses, read and refused alike.
    #[test]
    fn readers_accept_what_osmium_accepts() {
        let rings = "[[[0,0],[1,0],[1,1],[0,1],[0,0]]]";
        let dir = crate::util::TestDir::new(format!("mosaic-polygon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bom = format!("\u{feff}{{\"type\":\"Polygon\",\"coordinates\":{rings}}}");
        for name in ["a.geojson", "a.json", "a"] {
            std::fs::write(dir.join(name), &bom).unwrap();
            assert!(Polygon::read(&dir.join(name)).is_ok(), "{name}");
        }
        // The suffix .poly decides, whatever the file holds.
        std::fs::write(dir.join("a.poly"), &bom).unwrap();
        assert!(Polygon::read(&dir.join("a.poly")).is_err());
        std::fs::remove_dir_all(&dir).ok();
        let g =
            |c: &str| Polygon::from_geojson(&format!(r#"{{"type":"Polygon","coordinates":{c}}}"#));
        assert!(g(rings).is_ok());
        assert!(g("[[[0,0,0],[1,0,0],[1,1,0]]]").is_err());
        assert!(g("[[[0,0],[1,0],[1]]]").is_err());
        for n in ["01", "+1", "1.", ".5", "1e", "-", "1e400"] {
            assert!(g(&format!("[[[{n},0],[1,0],[1,1]]]")).is_err(), "{n}");
        }
        for n in ["-0", "0.5", "1e0", "1E+0", "-1.5e-1"] {
            assert!(g(&format!("[[[{n},0],[1,0],[1,1]]]")).is_ok(), "{n}");
        }
        let tab = format!("{{\"type\":\"Polygon\",\"coordinates\":{rings},\"n\":\"a\tb\"}}");
        assert!(Polygon::from_geojson(&tab).is_err());
        // Of names given twice, the last counts.
        let twice = format!(r#"{{"type":"Point","type":"Polygon","coordinates":{rings}}}"#);
        assert!(Polygon::from_geojson(&twice).is_ok());
        // END must be the whole line.
        assert!(Polygon::from_poly("t\n1\n 0 0\n 1 0\n 1 1\n END\nEND\n").is_err());
        assert!(Polygon::from_poly("t\n1\n 0 0\n 1 0\n 1 1\nEND\nEND \n").is_err());
        // Only the first section needs a ring.
        let p = Polygon::from_poly("a\n1\n 0 0\n 1 0\n 1 1\nEND\nEND\nb\nEND\n").unwrap();
        assert_eq!(p.segment_count(), 3);
    }

    #[test]
    fn poly_errors() {
        assert!(Polygon::from_poly("").is_err());
        assert!(Polygon::from_poly("t\nEND\n").is_err());
        assert!(Polygon::from_poly("t\n1\n 0 0\n 1 0\nEND\nEND\n").is_err());
        assert!(Polygon::from_poly("t\n1\n 0 0\n 1 0\n 1 1\n").is_err());
        assert!(Polygon::from_poly("t\n1\n 0 0\n 1 x\n 1 1\nEND\nEND\n").is_err());
        assert!(Polygon::from_poly("t\n1\n 0 0\n 1 0\n 1 91\nEND\nEND\n").is_err());
        // CR line ends and an open ring are fine.
        let p = Polygon::from_poly("t\r\n1\r\n 0 0\r\n 1 0\r\n 1 1\r\nEND\r\nEND\r\n").unwrap();
        assert_eq!(p.segment_count(), 3);
    }
}
