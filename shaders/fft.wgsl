// a lot of code used https://compute.toys/view/1187 as a heavy reference
// credit to that person this wouldve been much harder without them

const N = 1024;
const LOG2_N = 10;
const WORKGROUP_SIZE = 256;
const PI = 3.14159;

@group(0) @binding(0) var input_texture_real: texture_2d<f32>;
@group(0) @binding(1) var input_texture_imag: texture_2d<f32>;

@group(0) @binding(2) var output_texture_real: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var output_texture_imag: texture_storage_2d<rgba32float, write>;

@group(0) @binding(4) var<storage, read_write> complex_image: array<array<array<vec2f, 4>, 1024>, 1024>;

var<workgroup> temp: array<vec2f, 1024>;

fn reverse_bits(x: u32) -> u32 {
  return reverseBits(x) >> (32 - LOG2_N);
}

fn mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn complex_angle(angle: f32) -> vec2f {
  return vec2(cos(angle), sin(angle));
}

fn fft(local_index: u32, workgroup_index: u32, axis: vec2u, inverse: bool) {
  for (var channel = 0; channel < 4; channel++) {
    for (var i = 0u; i < N / WORKGROUP_SIZE; i++) {
      let j = local_index + i * WORKGROUP_SIZE;
      let coord = axis * j + (1 - axis) * workgroup_index;

      let k = reverse_bits(j);

      temp[k] = complex_image[coord.y][coord.x][channel];
      // temp[k] = vec2f(
      //   textureLoad(output_texture_real, coord)[channel],
      //   textureLoad(output_texture_imag, coord)[channel]
      // );
    }

    workgroupBarrier();

    let d = select(-1.0, 1.0, inverse);

    // this section is pretty much copy and pasted from the source at the top
    // sorry
    for (var p = 0u; p < LOG2_N; p++) {
      let s = 1u << p;

      for (var i = 0u; i < N / WORKGROUP_SIZE / 2; i++) {
        let j = local_index + i * WORKGROUP_SIZE;
        let k = j & (s - 1);
        let k0 = ((j >> p) << (p + 1)) + k;
        let k1 = k0 + s;
        let x0 = temp[k0];
        let x1 = mul(complex_angle(d * 2.0 * PI / f32(s * 2) * f32(k)), temp[k1]);

        temp[k0] = x0 + x1;
        temp[k1] = x0 - x1;
      }

      workgroupBarrier();
    }

    for (var i = 0u; i < N / WORKGROUP_SIZE; i++) {
      let j = local_index + i * WORKGROUP_SIZE;
      let coord = axis * j + (1 - axis) * workgroup_index;
      
      complex_image[coord.y][coord.x][channel] = temp[j] / select(1.0, N, inverse);
      // var color_real = textureLoad(output_texture_real, coord);
      // var color_imag = textureLoad(output_texture_imag, coord);

      // let new_channel_value = temp[j] / select(1.0, N, inverse);

      // color_real[channel] = new_channel_value.x;
      // color_imag[channel] = new_channel_value.y;
      
      // textureStore(output_texture_real, coord, color_real);
      // textureStore(output_texture_imag, coord, color_imag);
    }

    storageBarrier();
  }
}

@compute @workgroup_size(16, 16)
fn fft_begin(@builtin(global_invocation_id) id: vec3<u32>) {
  let dimensions = textureDimensions(input_texture_real);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  let color_real = textureLoad(input_texture_real, coord, 0);
  let color_imag = textureLoad(input_texture_imag, coord, 0);

  complex_image[coord.y][coord.x] = array<vec2f, 4>(
    vec2f(color_real.r, color_imag.r),
    vec2f(color_real.g, color_imag.g),
    vec2f(color_real.b, color_imag.b),
    vec2f(1, 0)
    // vec2f(color_real.a, color_imag.a)
  );
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_horizontal(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft(local_index, workgroup_id.x, vec2u(1, 0), false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_vertical(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft(local_index, workgroup_id.x, vec2u(0, 1), false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_inverse_horizontal(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft(local_index, workgroup_id.x, vec2u(1, 0), true);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_inverse_vertical(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft(local_index, workgroup_id.x, vec2u(0, 1), true);
}

@compute @workgroup_size(16, 16)
fn fft_end(@builtin(global_invocation_id) id: vec3u) {
  let dimensions = textureDimensions(output_texture_real);

  if (id.x >= dimensions.x || id.y >= dimensions.y) {
    return;
  }

  let coord = vec2u(id.xy);
  let color_array = complex_image[coord.y][coord.x];
  
  let color_real = vec4f(color_array[0].x, color_array[1].x, color_array[2].x, 1);
  let color_imag = vec4f(color_array[0].y, color_array[1].y, color_array[2].y, 1);

  textureStore(output_texture_real, coord, color_real);
  textureStore(output_texture_imag, coord, color_imag);
}