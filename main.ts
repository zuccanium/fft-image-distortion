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

  const module = device.createShaderModule({
    code: `
      @group(0) @binding(0) var inputTexture: texture_2d<f32>;
      @group(0) @binding(1) var outputTexture: texture_storage_2d<rgba8unorm, write>;
    
      @compute @workgroup_size(16, 16) fn compute(@builtin(global_invocation_id) id: vec3u) {
        let dimensions = textureDimensions(inputTexture);

        if (id.x >= dimensions.x || id.y >= dimensions.y) {
          return;
        }

        let coord = vec2u(id.xy);
        var color = textureLoad(inputTexture, coord, 0);

        color *= 0.5;
      
        textureStore(outputTexture, coord, color);
      }
    `
  });

  // const imageBytes = new Uint8Array([255, 0, 0, 255, 255, 255, 0, 255]);
  // const image = sharp(imageBytes, { raw: { height: 1, width: 2, channels: 4 } });
  const imageBytes = await Deno.readFile("./images/input.png");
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

  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: {
      module,
      entryPoint: "compute"
    },
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      {
        binding: 0,
        resource: inputTexture
      },
      {
        binding: 1,
        resource: outputTexture
      }
    ]
  });

  const encoder = device.createCommandEncoder();

  const pass = encoder.beginComputePass();

  pass.setPipeline(pipeline);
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