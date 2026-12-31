#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CreatureVisualBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl CreatureVisualBounds {
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    pub fn include(&mut self, other: Self) {
        for axis in 0..3 {
            self.min[axis] = self.min[axis].min(other.min[axis]);
            self.max[axis] = self.max[axis].max(other.max[axis]);
        }
    }

    pub fn is_valid(self) -> bool {
        self.min.into_iter().chain(self.max).all(f32::is_finite) && (0..3).all(|axis| self.min[axis] <= self.max[axis])
    }

    pub fn corners(self) -> [[f32; 3]; 8] {
        [
            [self.min[0], self.min[1], self.min[2]],
            [self.min[0], self.min[1], self.max[2]],
            [self.min[0], self.max[1], self.min[2]],
            [self.min[0], self.max[1], self.max[2]],
            [self.max[0], self.min[1], self.min[2]],
            [self.max[0], self.min[1], self.max[2]],
            [self.max[0], self.max[1], self.min[2]],
            [self.max[0], self.max[1], self.max[2]],
        ]
    }
}

pub fn grounded_root_height(
    surface_height: f32,
    clearance: f32,
    bounds: CreatureVisualBounds,
    scale: [f32; 3],
    rotation_columns: [f32; 9],
) -> f32 {
    if !surface_height.is_finite()
        || !clearance.is_finite()
        || !bounds.is_valid()
        || !scale.into_iter().all(|axis| axis.is_finite() && axis > 0.0)
        || !rotation_columns.into_iter().all(f32::is_finite)
    {
        return surface_height.max(0.0) + clearance.max(0.0);
    }

    let min_y = bounds
        .corners()
        .into_iter()
        .map(|corner| {
            let scaled = [corner[0] * scale[0], corner[1] * scale[1], corner[2] * scale[2]];
            rotation_columns[1] * scaled[0] + rotation_columns[4] * scaled[1] + rotation_columns[7] * scaled[2]
        })
        .fold(f32::INFINITY, f32::min);
    surface_height + clearance.max(0.0) - min_y
}

pub fn grounded_root_height_from_transformed_feet(
    surface_height: f32,
    clearance: f32,
    left_foot: CreatureVisualBounds,
    right_foot: CreatureVisualBounds,
) -> Result<f32, &'static str> {
    if !surface_height.is_finite()
        || !clearance.is_finite()
        || clearance < 0.0
        || !left_foot.is_valid()
        || !right_foot.is_valid()
    {
        return Err("grounding requires finite transformed foot bounds");
    }
    Ok(surface_height + clearance - left_foot.min[1].min(right_foot.min[1]))
}

