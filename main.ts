import sharp from "npm:sharp";
import { FourierTransform } from "./effects/FourierTransform.ts";
import { Offset } from "./effects/Offset.ts";
import { Output, Mp4OutputFormat, BufferTarget, VideoSampleSource, Quality, VideoSample } from "npm:mediabunny";
import { polyfillWebCodecsApi } from "npm:webcodecs-polyfill";

polyfillWebCodecsApi();

async function main() {
  const adapter = await navigator.gpu.requestAdapter({});

  if (!adapter)
    throw new Error("no adapter");

  const limit = 1024 * 1024 * 1024;

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: limit,
      maxStorageBufferBindingSize: limit,
      maxBindGroups: 8
    },
  });

  if (!device)
    throw new Error("no device");

  device.addEventListener("uncapturederror", e => {
    console.error(e.error);
  });

  const readTexture = async (name: string) => {
    const imageBytes = await Deno.readFile(`./images/${name}.png`);
    const image = sharp(imageBytes);
    const imageData = await image.raw().toBuffer({ resolveWithObject: true });

    const texture = device.createTexture({
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
      size: {
        width: imageData.info.width,
        height: imageData.info.height,
        depthOrArrayLayers: 1
      }
    });

    device.queue.writeTexture(
      { texture: texture },
      imageData.data,
      {
        offset: 0,
        bytesPerRow: imageData.info.width * 4,
        rowsPerImage: imageData.info.height
      },
      {
        width: imageData.info.width,
        height: imageData.info.height,
        depthOrArrayLayers: 1
      }
    );

    return texture;
  };

  const readTextureData = async (texture: GPUTexture) => {
    const bytesPerRow = Math.ceil(4 * 4 * texture.width / 256) * 256;
    const bufferSize = bytesPerRow * texture.height;
    
    const outputBuffer = device.createBuffer({
      size: bufferSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    const encoder = device.createCommandEncoder();

    encoder.copyTextureToBuffer(
      {
        texture: texture,
      },
      {
        buffer: outputBuffer,
        offset: 0,
        bytesPerRow: bytesPerRow,
        rowsPerImage: texture.height
      },
      {
        width: texture.width,
        height: texture.height
      }
    );
  
    const commandBuffer = encoder.finish();
  
    device.queue.submit([commandBuffer]);

    await outputBuffer.mapAsync(GPUMapMode.READ);

    const floatBuffer = new Float32Array(outputBuffer.getMappedRange());
    const uintBuffer = new Uint8Array(floatBuffer.length);

    // outputBuffer.unmap();
    // outputBuffer.destroy();

    let ptr = 0;

    for (let i = 0; i < floatBuffer.length; i++) {
      if (Math.floor(i / 4) % (bytesPerRow / 16) >= texture.width)
        continue;

      uintBuffer[ptr++] = Math.round(floatBuffer[i] * 255);
    }

    return uintBuffer;
  }

  const writeTexture = async (texture: GPUTexture, name: string) => {
    const uintBuffer = await readTextureData(texture);

    const outputPngData = await sharp(uintBuffer, {
      raw: {
        width: texture.width,
        height: texture.height,
        channels: 4,
      },
    })
      .png()
      .toBuffer();

    await Deno.writeFile(`./output/${name}.png`, outputPngData);
  };

  const inputTexture = await readTexture("resized_input_aki_small");

  const blackTexture = device.createTexture({
    format: "rgba8unorm",
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    size: {
      width: inputTexture.width,
      height: inputTexture.height,
      depthOrArrayLayers: 1
    }
  });

  const output = new Output({
    format: new Mp4OutputFormat(),
    target: new BufferTarget()
  });

  const videoSource = new VideoSampleSource({
    codec: "avc",
    quality: new Quality("very-high")
  });

  output.addVideoTrack(videoSource);

  await output.start();

  const fourierTransform = new FourierTransform();
  const offset = new Offset();

  await fourierTransform.init(device);
  await offset.init(device);
  
  const { realTexture: freqRealTexture, imagTexture: freqImagTexture } = fourierTransform.run({
    realTexture: inputTexture,
    imagTexture: blackTexture,
    inverse: false
  });

  for (let i = 0; i < 10; i++) {
    const { texture: offsetFreqRealTexture } = offset.run({
      offset1: [0, i],
      offset2: [-2, -1],
      texture: freqRealTexture
    });

    const { realTexture: timeRealTexture, imagTexture: timeImagTexture } = fourierTransform.run({
      realTexture: offsetFreqRealTexture,
      imagTexture: freqImagTexture,
      inverse: true
    });

    const buffer = await readTextureData(timeRealTexture);

    const frame = new VideoFrame(buffer, {
      format: "RGBA",
      codedWidth: timeRealTexture.width,
      codedHeight: timeRealTexture.height,
      timestamp: i * 1000 * 1000 * 0.25,
      duration: 1000 * 1000 * 0.25
    });

    const sample = new VideoSample(frame, {
      timestamp: i * 0.25,
      duration: 0.25
    });

    await videoSource.add(sample);

    sample.close();
  }

  await videoSource.close();
  await output.finalize();
  
  const { buffer } = output.target;

  if (!buffer)
    throw new Error("no buffer");

  await Deno.writeFile("./output/buh.mp4", new Uint8Array(buffer));
}

main();