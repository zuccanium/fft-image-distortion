struct Uniforms {
  isI444: u32,
  isI420: u32
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> input_buffer: array<u32>;
@group(0) @binding(2) var output_texture: texture_storage_2d<rgba32float, write>;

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

  var rgba = vec4f();

  if (uniforms.isI444 == 1u) {
    let y = f32(read_byte(index + planeStride * 0)) / 255f;
    let u = f32(read_byte(index + planeStride * 1)) / 255f - 0.5f;
    let v = f32(read_byte(index + planeStride * 2)) / 255f - 0.5f;

    rgba = vec4f(
      y + 1.402f * v,
      y - 0.344f * u - 0.714f * v,
      y + 1.772f * u,
      1f
    );
  } else if (uniforms.isI420 == 1u) {
    let y = f32(read_byte(index)) / 255f;
    
    let byteShift = 2 * (planeStride % 4);
    
    let u = f32((read_byte(index + planeStride) >> byteShift) % 4) / 4f - 0.5f;
    let v = f32((read_byte(index + planeStride + planeStride / 4) >> byteShift) % 4) / 4f - 0.5f;

    rgba = vec4f(
      y + 1.402f * v,
      y - 0.344f * u - 0.714f * v,
      y + 1.772f * u,
      1f
    );
  }

  textureStore(output_texture, coord, rgba);
}