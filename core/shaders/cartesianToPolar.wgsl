const PI = 3.14159;

@group(0) @binding(0) var input_texture_x: texture_2d<f32>;
@group(0) @binding(1) var input_texture_y: texture_2d<f32>;
@group(0) @binding(2) var output_texture_r: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var output_texture_theta: texture_storage_2d<rgba32float, write>;

fn normalize_angles(angle: vec4f) -> vec4f {
  return select(angle, angle + 2 * PI, angle < vec4f(0f));
}

@compute @workgroup_size(16, 16)
fn cartesian_to_polar(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(input_texture_x);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  
  let x = textureLoad(input_texture_x, coord, 0);
  let y = textureLoad(input_texture_y, coord, 0);

  let r = sqrt(x * x + y * y);
  var theta = normalize_angles(atan2(y, x));

  textureStore(output_texture_r, coord, r);
  textureStore(output_texture_theta, coord, theta);
}