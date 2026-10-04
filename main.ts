import sharp from "npm:sharp";

async function main() {
  const adapter = await navigator.gpu.requestAdapter();

  if (!adapter)
    throw new Error("no adapter");

  const device = await adapter.requestDevice();

  if (!device)
    throw new Error("no device");

  device.addEventListener("uncapturederror", e => {
    console.error(e.error);
  });

  const shaderCode = await Deno.readTextFile("./shaders/fft.wgsl");

  const module = device.createShaderModule({
    code: shaderCode
  });

  // const imageBytes = new Uint8Array([255, 0, 0, 255, 255, 255, 0, 255]);
  // const image = sharp(imageBytes, { raw: { height: 1, width: 2, channels: 4 } });
  const imageBytes = await Deno.readFile("./images/resized_input.png");
  const image = sharp(imageBytes);

  const imageData = await image.raw().toBuffer({ resolveWithObject: true });

  const bytesPerRow = Math.ceil(4 * imageData.info.width / 256) * 256;
  const bufferSize = bytesPerRow * imageData.info.height;

  const inputTexture = device.createTexture({
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    size: {
      width: imageData.info.width,
      height: imageData.info.height,
      depthOrArrayLayers: 1
    }
  });

  const outputTexture = device.createTexture({
    format: "rgba8unorm",
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    size: {
      width: inputTexture.width,
      height: inputTexture.height,
      depthOrArrayLayers: 1
    }
  });
  
  const complexImageBuffer = device.createBuffer({
    size: inputTexture.width * inputTexture.height * 4 * 4 * 2,
    usage: GPUBufferUsage.STORAGE
  });

  const outputBuffer = device.createBuffer({
    size: bufferSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });
  
  device.queue.writeTexture(
    { texture: inputTexture },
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

  {
    const beginPipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module,
        entryPoint: "fft_begin"
      },
    });

    const bindGroup = device.createBindGroup({
      layout: beginPipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: inputTexture
        },
        {
          binding: 2,
          resource: complexImageBuffer
        }
      ]
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
  
    pass.setPipeline(beginPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(imageData.info.width / 16), Math.ceil(imageData.info.height / 16), 1);
    pass.end();
  
    const commandBuffer = encoder.finish();
  
    device.queue.submit([commandBuffer]);
  }

  const doPasses = (inverse: boolean) => {
    const directions = ["horizontal", "vertical"];

    for (const direction of directions) {
      const pipeline = device.createComputePipeline({
        layout: "auto",
        compute: {
          module,
          entryPoint: (inverse ? "i" : "") + "fft_" + direction
        },
      });

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          {
            binding: 2,
            resource: complexImageBuffer
          }
        ]
      });

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
    
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(imageData.info.height, 1, 1);
      pass.end();
    
      const commandBuffer = encoder.finish();
    
      device.queue.submit([commandBuffer]);
    }
  }

  doPasses(false);

  {
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module,
        entryPoint: "distort"
      },
    });

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 2,
          resource: complexImageBuffer
        }
      ]
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
  
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(imageData.info.width / 16), Math.ceil(imageData.info.height / 16), 1);
    pass.end();
  
    const commandBuffer = encoder.finish();
  
    device.queue.submit([commandBuffer]);
  }

  doPasses(true);

  {
    const endPipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module,
        entryPoint: "fft_end"
      },
    });

    const bindGroup = device.createBindGroup({
      layout: endPipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: inputTexture
        },
        {
          binding: 1,
          resource: outputTexture
        },
        {
          binding: 2,
          resource: complexImageBuffer
        }
      ]
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
  
    pass.setPipeline(endPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(imageData.info.width / 16), Math.ceil(imageData.info.height / 16), 1);
    pass.end();

    encoder.copyTextureToBuffer(
      {
        texture: outputTexture,
      },
      {
        buffer: outputBuffer,
        offset: 0,
        bytesPerRow: bytesPerRow,
        rowsPerImage: outputTexture.height
      },
      {
        width: outputTexture.width,
        height: outputTexture.height
      }
    );
  
    const commandBuffer = encoder.finish();
  
    device.queue.submit([commandBuffer]);
  }

  await outputBuffer.mapAsync(GPUMapMode.READ);

  const outputData = new Uint8Array(outputBuffer.getMappedRange());
  const outputPngData = await sharp(outputData, {
    raw: {
      width: outputTexture.width,
      height: outputTexture.height,
      channels: 4,
    }
  })
    .png()
    .toBuffer();

  await Deno.writeFile("./output/output.png", outputPngData);

  outputBuffer.unmap();

  outputBuffer.destroy();
  outputTexture.destroy();
  inputTexture.destroy();
}

main();