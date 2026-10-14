// a lot of code used https://compute.toys/view/1187 as a heavy reference
// credit to that person this wouldve been much harder without them

const WORKGROUP_SIZE = 128;
const PI = 3.14159;
const CHANNELS = 3;

struct Uniforms {
  n: vec2u,
  m: vec2u,
  inverse: u32,
  bluestein: u32
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var input_texture_real: texture_2d<f32>;
@group(1) @binding(1) var input_texture_imag: texture_2d<f32>;

@group(2) @binding(0) var<storage, read_write> chirp_x: array<vec2f>;
@group(2) @binding(1) var<storage, read_write> chirp_y: array<vec2f>;

@group(3) @binding(0) var output_texture_real: texture_storage_2d<rgba32float, write>;
@group(3) @binding(1) var output_texture_imag: texture_storage_2d<rgba32float, write>;

@group(4) @binding(0) var<storage, read_write> fft_buffer: array<vec2f>;

@group(5) @binding(0) var<storage, read_write> complex_image: array<vec2f>;
@group(5) @binding(1) var<storage, read_write> chirp_kernel: array<vec2f>;

var<workgroup> temp: array<vec2f, 512>;

fn reverse_bits(x: u32, log2n: u32) -> u32 {
  return reverseBits(x) >> (32 - log2n);
}

fn mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn complex_angle(angle: f32) -> vec2f {
  return vec2(cos(angle), sin(angle));
}

fn coord_to_index(coord: vec2u) -> u32 {
  return coord.y * uniforms.m.x + coord.x;
}

fn coord_channel_to_index(coord: vec2u, channel: u32) -> u32 {
  return coord_to_index(coord) + channel * uniforms.m.x * uniforms.m.y;
}

fn generate_chirp(t: f32, n: f32) -> vec2f {
  return complex_angle(PI * t * t / n);
}

fn fft(offset: u32, local_index: u32, workgroup_index: u32, axis: vec2u, inverse: bool) {
  let n = dot(uniforms.m * axis, vec2u(1, 1));
  let log2n = u32(log2(f32(n)));

  for (var i = 0u; i < n / WORKGROUP_SIZE; i++) {
    let j = local_index + i * WORKGROUP_SIZE;
    let coord = axis * j + (1 - axis) * workgroup_index;

    let k = reverse_bits(j, log2n);

    temp[k] = fft_buffer[coord_to_index(coord) + offset];
  }

  workgroupBarrier();

  let d = select(-1.0, 1.0, inverse);

  // this section is pretty much copy and pasted from the source at the top
  // sorry
  for (var p = 0u; p < log2n; p++) {
    let s = 1u << p;

    for (var i = 0u; i < n / WORKGROUP_SIZE / 2; i++) {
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

  for (var i = 0u; i < n / WORKGROUP_SIZE; i++) {
    let j = local_index + i * WORKGROUP_SIZE;
    let coord = axis * j + (1 - axis) * workgroup_index;
    
    fft_buffer[coord_to_index(coord) + offset] = temp[j] / sqrt(f32(n));
  }
}

@compute @workgroup_size(16, 16)
fn fft_generate_chirps(@builtin(global_invocation_id) id: vec3<u32>) {
  let coord = vec2u(id.xy);

  let premulImagSign = select(-1.0, 1.0, uniforms.inverse == 1);

  if (coord.y == 0 && coord.x < uniforms.m.x) {
    if (coord.x < uniforms.n.x) {
      chirp_x[coord.x] = vec2f(1f, premulImagSign) * generate_chirp(f32(coord.x), f32(uniforms.n.x));
    } else {
      chirp_x[coord.x] = vec2f(0);
    }
  }

  if (coord.x == 0 && coord.y < uniforms.m.y) {
    if (coord.y < uniforms.n.y) {
      chirp_y[coord.y] = vec2f(1f, premulImagSign) * generate_chirp(f32(coord.y), f32(uniforms.n.y));
    } else {
      chirp_y[coord.y] = vec2f(0);
    }
  }

  if (all(coord < uniforms.m)) {
    var t = vec2i(coord.xy);

    if (u32(t.x) > uniforms.m.x - uniforms.n.x) {
      t.x -= i32(uniforms.m.x);
    }

    if (u32(t.y) > uniforms.m.y - uniforms.n.y) {
      t.y -= i32(uniforms.m.y);
    }

    let valid = all((coord < uniforms.n) | (coord > uniforms.m - uniforms.n));

    if (valid) {
      fft_buffer[coord_to_index(coord)] = vec2f(1f, -premulImagSign) * mul(
        generate_chirp(f32(t.x), f32(uniforms.n.x)),
        generate_chirp(f32(t.y), f32(uniforms.n.y))
      );
    } else {
      fft_buffer[coord_to_index(coord)] = vec2f(0);
    }
  }

  storageBarrier();
}

@compute @workgroup_size(16, 16)
fn fft_begin(@builtin(global_invocation_id) id: vec3<u32>) {
  let coord = vec2u(id.xy);

  if (id.x >= uniforms.n.x || id.y >= uniforms.n.y) {
    for (var channel = 0u; channel < CHANNELS; channel++) {
      fft_buffer[coord_channel_to_index(coord, channel)] = vec2f(0);
    }

    return;
  }
  
  let color_real = textureLoad(input_texture_real, coord, 0);
  let color_imag = textureLoad(input_texture_imag, coord, 0);

  let chirp_x_factor = chirp_x[coord.x];
  let chirp_y_factor = chirp_y[coord.y];

  for (var channel = 0u; channel < CHANNELS; channel++) {
    var val = vec2f(color_real[channel], color_imag[channel]);

    if (uniforms.bluestein == 1) {
      val = mul(val, chirp_x_factor);
      val = mul(val, chirp_y_factor);
    }

    fft_buffer[coord_channel_to_index(coord, channel)] = val;
  }
}

fn fft_complex_image(local_index: u32, workgroup_index: u32, axis: vec2u, inverse: bool) {
  for (var channel = 0u; channel < CHANNELS; channel++) {
    fft(
      channel * uniforms.m.x * uniforms.m.y,
      local_index,
      workgroup_index,
      axis,
      inverse
    );
  }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_kernel_horizontal(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft(0, local_index, workgroup_id.x, vec2u(1, 0), false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_kernel_vertical(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft(0, local_index, workgroup_id.x, vec2u(0, 1), false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_image_horizontal(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft_complex_image(local_index, workgroup_id.x, vec2u(1, 0), false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_image_vertical(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft_complex_image(local_index, workgroup_id.x, vec2u(0, 1), false);
}

@compute @workgroup_size(16, 16)
fn fft_convolve(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= uniforms.m.x || id.y >= uniforms.m.y) {
    return;
  }

  let coord = vec2u(id.xy);

  for (var channel = 0u; channel < CHANNELS; channel++) {
    var freq_image_value = complex_image[coord_channel_to_index(coord, channel)];
    var freq_kernel_value = chirp_kernel[coord_to_index(coord)];

    let value = mul(freq_image_value, freq_kernel_value);

    complex_image[coord_channel_to_index(coord, channel)] = value;
  }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_image_inverse_horizontal(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft_complex_image(local_index, workgroup_id.x, vec2u(1, 0), true);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn fft_image_inverse_vertical(
  @builtin(local_invocation_index) local_index: u32,
  @builtin(workgroup_id) workgroup_id: vec3u
) {
  fft_complex_image(local_index, workgroup_id.x, vec2u(0, 1), true);
}

@compute @workgroup_size(16, 16)
fn fft_end(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= uniforms.n.x || id.y >= uniforms.n.y) {
    return;
  }

  let coord = vec2u(id.xy);
  
  var color_real = textureLoad(input_texture_real, coord, 0);
  var color_imag = textureLoad(input_texture_imag, coord, 0);
  
  color_real.a = 1;
  color_imag.a = 1;

  for (var channel = 0u; channel < CHANNELS; channel++) {
    // 128x128 (256x256) -> * 256 * 256 (2^16)
    // 128x256 (256x512) -> * 16 (2^4)
    // 256x256 (512x512) -> / 256 (2^-8)
    // var scale = select(1f, 1f / f32(uniforms.m.x * uniforms.m.y), true);

    var val = fft_buffer[coord_channel_to_index(coord, channel)];

    if (uniforms.bluestein == 1) {
      val = mul(val, chirp_x[coord.x]);
      val = mul(val, chirp_y[coord.y]);
    }

    color_real[channel] = val.x;
    color_imag[channel] = val.y;
  }

  textureStore(output_texture_real, coord, color_real);
  textureStore(output_texture_imag, coord, color_imag);
}