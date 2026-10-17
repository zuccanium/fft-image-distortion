const PI = 3.14159;

@group(0) @binding(0) var input_texture_real: texture_2d<f32>;
@group(0) @binding(1) var input_texture_imag: texture_2d<f32>;
@group(0) @binding(2) var output_texture_real: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var output_texture_imag: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn cooker(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(input_texture_real);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2(id.xy);

  let wrappedCoord = select(vec2i(coord), vec2i(coord) - vec2i(dimensions), coord > dimensions / 2);
  
  let real = textureLoad(input_texture_real, coord, 0);
  let imag = textureLoad(input_texture_imag, coord, 0);

  var real_out = real;
  var imag_out = imag;

  for (var channel = 0; channel < 4; channel++) {
    var num = vec2f(real[channel], imag[channel]);

    // let angle = length(vec2f(coord)) / 100f;
    // let matrix = mat2x2(cos(angle), sin(angle), -sin(angle), cos(angle));

    // num *= matrix;

    // if (length(num) > 0.01f) {
    //   // let angle = f32(wrappedCoord.x);
    //   // let matrix = mat2x2(cos(angle), sin(angle), -sin(angle), cos(angle));
      
    //   // num *= matrix;

    //   num *= 0.2f;
    // }

    if (abs(max(wrappedCoord.x, wrappedCoord.y) - 100) > 30) {
      num *= 3f;
    }

    real_out[channel] = num.x;
    imag_out[channel] = num.y;
  }

  textureStore(output_texture_real, coord, real_out);
  textureStore(output_texture_imag, coord, imag_out);
}