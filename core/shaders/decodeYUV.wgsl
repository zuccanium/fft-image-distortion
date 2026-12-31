struct Uniforms {
  isI444: u32,
  isI420: u32
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> input_buffer: array<u32>;
@group(0) @binding(2) var output_texture: texture_storage_2d<rgba32float, write>;

const bt601: mat3x3f = mat3x3f(
  1f,             1f,     1f,
  0f,     -0.344136f, 1.772f,
  1.402f, -0.714136f,     0f
);

fn read_byte(index: u32) -> u32 {
  let u8s = unpack4xU8(input_buffer[index / 4]);
  let value = u8s[index % 4];

  return value;
}

@compute @workgroup_size(16, 16)
fn decodeYUV(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(output_texture);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  let index = coord.y * dimensions.x + coord.x;

  let planeStride = dimensions.x * dimensions.y;

  var y = 0f;
  var u = 0f;
  var v = 0f;

  if (uniforms.isI444 == 1u) {
    y = f32(read_byte(index + planeStride * 0)) / 255f;
    u = f32(read_byte(index + planeStride * 1)) / 255f;
    v = f32(read_byte(index + planeStride * 2)) / 255f;
  } else if (uniforms.isI420 == 1u) {
    let packedIndex = coord.y / 4 * dimensions.x + coord.x / 2;
    
    y = f32(read_byte(index)) / 255f;
    u = f32(read_byte(packedIndex + planeStride)) / 255f;
    v = f32(read_byte(packedIndex + planeStride + planeStride / 4)) / 255f;
  }

  let rgba = vec4f(bt601 * vec3f(y, u - 0.5f, v - 0.5f), 1f);

  textureStore(output_texture, coord, clamp(rgba, vec4f(0f), vec4f(1f)));
}