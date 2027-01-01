import { FourierTransform } from "../core/effects/FourierTransform.ts";
import { Offset } from "../core/effects/Offset.ts";
import { CartesianToPolar } from "../core/effects/CartesianToPolar.ts";
import { Input, Output, Mp4OutputFormat, BufferTarget, VideoSampleSource, Quality, VideoSample, BlobSource, Mp4InputFormat, VideoSampleSink } from "mediabunny";
import { Cooker } from "../core/effects/Cooker.ts";
import { create, globals } from "webgpu";
import { readFile, writeFile } from "node:fs/promises";
import sharp from "sharp";

Object.assign(globalThis, globals);
const navigator = { gpu: create([]) };

async function main() {
  const adapter = await navigator.gpu.requestAdapter({});

  if (!adapter)
    throw new Error("no adapter");

  const limit = 1024 * 1024 * 1024;

  console.log(adapter.limits.maxBindGroups)

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: limit,
      maxStorageBufferBindingSize: limit,
      maxComputeWorkgroupStorageSize: 49152,
      maxBindGroups: 4
    },
  });

  if (!device)
    throw new Error("no device");

  device.addEventListener("uncapturederror", e => {
    console.error(e.error);
  });

  const yuvToRgbaModule = device.createShaderModule({
    code: await readFile("../core/shaders/decodeYUV.wgsl", "utf8")
  });

  const yuvToRgbaPipeline = device.createComputePipeline({
    layout: "auto",
    compute: {
      module: yuvToRgbaModule,
      entryPoint: "decodeYUV"
    }
  });

  const readVideoTextures = async function*(file: string) {
    const videoBytes = await readFile(file, "utf8");
    const videoBlob = new Blob([videoBytes], { type: "application/mp4" });

    const input = new Input({
      source: new BlobSource(videoBlob),
      formats: [new Mp4InputFormat()]
    });

    const videoTrack = await input.getPrimaryVideoTrack();

    if (!videoTrack)
      throw new Error("no video track");

    const displayWidth = await videoTrack.getDisplayWidth();
    const displayHeight = await videoTrack.getDisplayHeight();

    const sink = new VideoSampleSink(videoTrack);

    for await (const sample of sink.samples()) {
      const frame = sample.toVideoFrame();

      const imageData = new Uint8Array(Math.ceil(frame.allocationSize() / 4) * 4);

      await frame.copyTo(imageData);

      if (["I444", "I420"].includes(frame.format!)) {
        const buffer = device.createBuffer({
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          size: Math.ceil(imageData.byteLength / 4) * 4
        });

        const texture = device.createTexture({
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
          format: "rgba32float",
          size: {
            width: displayWidth,
            height: displayHeight,
            depthOrArrayLayers: 1
          }
        });

        const uniformsBuffer = device.createBuffer({
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          size: 2 * 4
        });

        const uniforms = new Uint32Array([
          frame.format == "I444" ? 1 : 0,
          frame.format == "I420" ? 1 : 0
        ]);
        
        device.queue.writeBuffer(buffer, 0, imageData);
        device.queue.writeBuffer(uniformsBuffer, 0, uniforms);

        const encoder = device.createCommandEncoder();

        const pass = encoder.beginComputePass();

        const bindGroup = device.createBindGroup({
          layout: yuvToRgbaPipeline.getBindGroupLayout(0),
          entries: [
            {
              binding: 0,
              resource: uniformsBuffer
            },
            {
              binding: 1,
              resource: buffer
            },
            {
              binding: 2,
              resource: texture
            }
          ]
        });

        pass.setPipeline(yuvToRgbaPipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(displayWidth / 16), Math.ceil(displayHeight / 16), 1);
        pass.end();

        device.queue.submit([encoder.finish()]);

        yield texture;
      } else {
        throw new Error(`unrecognized format ${frame.format}`);
      }

      frame.close();
      sample.close();
    }
  };

  const readTexture = async (file: string) => {
    const imageBytes = await readFile(file);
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

      // uintBuffer[ptr++] = Math.min(Math.max(Math.round(floatBuffer[i] * 255), 0), 255);
      uintBuffer[ptr++] = Math.round(floatBuffer[i] * 255);
    }

    return uintBuffer;
  }

  const writeTexture = async (texture: GPUTexture, file: string) => {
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

    await writeFile(file, outputPngData);
  };

  const fourierTransform = new FourierTransform();
  const offset = new Offset();
  const cartesianToPolar = new CartesianToPolar();
  const cooker = new Cooker();

  await fourierTransform.init(device, await readFile("../core/shaders/fft.wgsl", "utf-8"));
  await offset.init(device, await readFile("../core/shaders/offset.wgsl", "utf-8"));
  await cartesianToPolar.init(device, await readFile("../core/shaders/cooker.wgsl", "utf-8"));
  await cooker.init(device, await readFile("../core/shaders/cooker.wgsl", "utf-8"));

  // let i = 0;
  
  // for await (const textureFrame of readVideoTextures("moosmall")) {
  //   const blackTexture = device.createTexture({
  //     format: "rgba8unorm",
  //     usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
  //     size: {
  //       width: textureFrame.width,
  //       height: textureFrame.height,
  //       depthOrArrayLayers: 1
  //     }
  //   });

  //   const { realTexture: freqRealTexture, imagTexture: freqImagTexture } = fourierTransform.run({
  //     realTexture: textureFrame,
  //     imagTexture: blackTexture,
  //     inverse: false
  //   });

  //   const { textureReal: textureCookedReal, textureImag: textureCookedImag } = cooker.run({
  //     textureReal: freqRealTexture,
  //     textureImag: freqImagTexture
  //   });

  //   // const { texture: offsetFreqRealTexture } = offset.run({
  //   //   offset1: [0, 4],
  //   //   offset2: [-1, -2],
  //   //   texture: textureCookedReal
  //   // });

  //   const { realTexture: timeRealTexture, imagTexture: timeImagTexture } = fourierTransform.run({
  //     realTexture: textureCookedReal,
  //     imagTexture: textureCookedImag,
  //     inverse: true
  //   });

  //   // const { textureR: freqTextureR, textureTheta: freqTextureTheta } = cartesianToPolar.run({
  //   //   textureX: textureCookedReal,
  //   //   textureY: textureCookedImag
  //   // });

  //   writeTexture(timeRealTexture, `moo/${i}`);

  //   i++;
  // }

  // const texture = await readTexture("beachphoto");

  // const blackTexture = device.createTexture({
  //   format: "rgba8unorm",
  //   usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
  //   size: {
  //     width: texture.width,
  //     height: texture.height,
  //     depthOrArrayLayers: 1
  //   }
  // });

  // const { realTexture: freqRealTexture, imagTexture: freqImagTexture } = fourierTransform.run({
  //   realTexture: texture,
  //   imagTexture: blackTexture,
  //   inverse: false
  // });
  
  // const { textureReal: textureCookedReal, textureImag: textureCookedImag } = cooker.run({
  //   textureReal: freqRealTexture,
  //   textureImag: freqImagTexture
  // });

  // const { realTexture: timeRealTexture, imagTexture: timeImagTexture } = fourierTransform.run({
  //   realTexture: textureCookedReal,
  //   imagTexture: textureCookedImag,
  //   inverse: true
  // });

  // writeTexture(timeRealTexture, `buhh`);
}

main();