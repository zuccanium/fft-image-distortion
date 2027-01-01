struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) texcoord: vec2f 
};

@group(0) @binding(0) var textureSampler: sampler;
@group(0) @binding(1) var texture: texture_2d<f32>;

@vertex fn vertexShader(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let positions = array(
    vec2f(0, 0),
    vec2f(1, 0),
    vec2f(0, 1),

    vec2f(0, 1),
    vec2f(1, 0),
    vec2f(1, 1),
  );

  let position = positions[vertexIndex];

  return VertexOutput(vec4f(position * 2 - 1, 0, 1), vec2(position.x, 1 - position.y));
}

@fragment fn fragmentShader(vertexOutput: VertexOutput) -> @location(0) vec4f {
  return textureSample(texture, textureSampler, vertexOutput.texcoord) % 1;
}