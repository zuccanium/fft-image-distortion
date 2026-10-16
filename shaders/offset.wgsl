struct Uniforms {
  offset1: vec2i,
  offset2: vec2i
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(0) @binding(1) var input_texture: texture_2d<f32>;
@group(0) @binding(2) var output_texture: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn offset(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(input_texture);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  let color1 = textureLoad(input_texture, vec2i(coord) + uniforms.offset1, 0);
  let color2 = textureLoad(input_texture, vec2i(coord) + uniforms.offset2, 0);

  textureStore(output_texture, coord, color1 + color2);
}