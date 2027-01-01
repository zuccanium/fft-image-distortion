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

  // this is the area you should modify
  // vvvvvvvvvvvvvvvvvvvv
  
  // for each channel (r, g, b, a)
  for (var channel = 0; channel < 4; channel++) {
    // get the complex number associated with that pixel
    var channelComplexValue = vec2f(real[channel], imag[channel]);

    // get the distance from the pixel to the origin
    let wrappedLength = length(vec2f(wrappedCoord));

    // only operate on pixels in a ring around the origin
    if (wrappedLength > 1 && wrappedLength < 10) {
      // do whatever this is
      channelComplexValue.x = abs(channelComplexValue.x / mix(channelComplexValue.y, 1, 0.05));
    }

    // output the modified complex value in the corresponding channel
    real_out[channel] = channelComplexValue.x;
    imag_out[channel] = channelComplexValue.y;
  }

  // ^^^^^^^^^^^^^^^^^^^

  textureStore(output_texture_real, coord, real_out);
  textureStore(output_texture_imag, coord, imag_out);
}