// a lot of code used https://compute.toys/view/1187 as a heavy reference
// credit to that person this wouldve been much harder without them

const N = 1024;
const LOG2_N = 10;
const WORKGROUP_SIZE = 256;
const PI = 3.14159;

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn offset(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(input_texture);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  let color1 = textureLoad(input_texture, vec2i(coord) + vec2i(0, 4), 0);
  let color2 = textureLoad(input_texture, vec2i(coord) + vec2i(-2, -1), 0);

  textureStore(output_texture, coord, color1 + color2);
}