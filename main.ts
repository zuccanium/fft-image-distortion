import sharp from "npm:sharp";
import { FourierTransform } from "./effects/FourierTransform.ts";
import { Offset } from "./effects/Offset.ts";

async function main() {
  const adapter = await navigator.gpu.requestAdapter({});

  if (!adapter)
    throw new Error("no adapter");

  const limit = 1024 * 1024 * 1024;

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: limit,
      maxStorageBufferBindingSize: limit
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

  const writeTexture = async (texture: GPUTexture, name: string) => {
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

    for (let i = 0; i < floatBuffer.length; i++) {
      uintBuffer[i] = Math.round(floatBuffer[i] * 255);
    }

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

    outputBuffer.unmap();
    outputBuffer.destroy();
  };

  const inputTexture = await readTexture("resized_input_aki");

  const blackTexture = device.createTexture({
    format: "rgba8unorm",
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    size: {
      width: inputTexture.width,
      height: inputTexture.height,
      depthOrArrayLayers: 1
    }
  });

  const fourierTransform = new FourierTransform();

  await fourierTransform.init(device);

  const { realTexture: freqRealTexture, imagTexture: freqImagTexture } = fourierTransform.run({
    realTexture: inputTexture,
    imagTexture: blackTexture,
    inverse: false
  });

  writeTexture(freqRealTexture, "freq-real");
  writeTexture(freqImagTexture, "freq-imag");

  const offset = new Offset();

  await offset.init(device);

  const { texture: offsetFreqRealTexture } = offset.run({
    texture: freqRealTexture
  });

  const { realTexture: timeRealTexture, imagTexture: timeImagTexture } = fourierTransform.run({
    realTexture: offsetFreqRealTexture,
    imagTexture: freqImagTexture,
    inverse: true
  });

  writeTexture(timeRealTexture, "time-real");
  writeTexture(timeImagTexture, "time-imag");
}

main();