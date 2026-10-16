@group(0) @binding(0) var<storage, read> input_buffer: array<u32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;

fn read_byte(index: u32) -> f32 {
  let u8s = unpack4xU8(input_buffer[index / 4]);
  let value = u8s[index % 4];

  return f32(value) / 255f;
}

@compute @workgroup_size(16, 16)
fn decode(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(output_texture);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  let index = coord.y * dimensions.x + coord.x;

  let planeStride = dimensions.x * dimensions.y;

  let y = read_byte(index + planeStride * 0);
  let u = read_byte(index + planeStride * 1) - 0.5;
  let v = read_byte(index + planeStride * 2) - 0.5;

  let rgba = vec4f(
    y + 1.402f * v,
    y - 0.344f * u - 0.714f * v,
    y + 1.772f * u,
    1f
  );

  textureStore(output_texture, coord, rgba);
}