import { Effect } from "../infrastructure/Effect.ts";

interface Input {
  realTexture: GPUTexture;
  imagTexture: GPUTexture;
  inverse: boolean;
};

interface Output {
  realTexture: GPUTexture;
  imagTexture: GPUTexture;
};

export class FourierTransform extends Effect<Input, Output> {
  private horizontalPipeline!: GPUComputePipeline;
  private verticalPipeline!: GPUComputePipeline;
  private horizontalInversePipeline!: GPUComputePipeline;
  private verticalInversePipeline!: GPUComputePipeline;
  
  private beginPipeline!: GPUComputePipeline;
  private endPipeline!: GPUComputePipeline;

  public override async init(device: GPUDevice): Promise<void> {
    await super.init(device);

    const shaderCode = await Deno.readTextFile("./shaders/fft.wgsl");
    
    const module = device.createShaderModule({
      code: shaderCode
    });

    const createPipelineGeneric = (entryPoint: string) => {
      return device.createComputePipeline({
        layout: "auto",
        compute: {
          module,
          entryPoint
        }
      });
    }
    
    const createRegularPassPipeline = (direction: "horizontal" | "vertical", inverse: boolean) => {
      return createPipelineGeneric("fft_" + (inverse ? "inverse_" : "") + direction);
    };

    this.horizontalPipeline = createRegularPassPipeline("horizontal", false);
    this.verticalPipeline = createRegularPassPipeline("vertical", false);
    this.horizontalInversePipeline = createRegularPassPipeline("horizontal", true);
    this.verticalInversePipeline = createRegularPassPipeline("vertical", true);

    this.beginPipeline = createPipelineGeneric("fft_begin");
    this.endPipeline = createPipelineGeneric("fft_end");
  }

  public run(input: Input): Output {
    const complexImageBuffer = this.device.createBuffer({
      label: "complexImageBuffer",
      size: input.realTexture.width * input.realTexture.height * 4 * 4 * 2,
      usage: GPUBufferUsage.STORAGE
    });

    const outputRealTexture = this.device.createTexture({
      label: "outputRealTexture",
      size: {
        width: input.realTexture.width,
        height: input.realTexture.height,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });
    
    const outputImagTexture = this.device.createTexture({
      label: "outputImagTexture",
      size: {
        width: input.imagTexture.width,
        height: input.imagTexture.height,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    const doBeginPass = () => {
      const encoder = this.device.createCommandEncoder();

      const bindGroup = this.device.createBindGroup({
        layout: this.beginPipeline.getBindGroupLayout(0),
        entries: [
          {
            binding: 0,
            resource: input.realTexture
          },
          {
            binding: 1,
            resource: input.imagTexture
          },
          {
            binding: 4,
            resource: complexImageBuffer
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(this.beginPipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(input.realTexture.width / 16), Math.ceil(input.realTexture.height / 16), 1);
      pass.end();

      this.device.queue.submit([encoder.finish()]);
    };

    const doEndPass = () => {
      const encoder = this.device.createCommandEncoder();

      const bindGroup = this.device.createBindGroup({
        layout: this.endPipeline.getBindGroupLayout(0),
        entries: [
          {
            binding: 2,
            resource: outputRealTexture
          },
          {
            binding: 3,
            resource: outputImagTexture
          },
          {
            binding: 4,
            resource: complexImageBuffer
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(this.endPipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(input.realTexture.width / 16), Math.ceil(input.realTexture.height / 16), 1);
      pass.end();
      
      this.device.queue.submit([encoder.finish()]);
    };

    const doRegularPass = (pipeline: GPUComputePipeline) => {
      const encoder = this.device.createCommandEncoder();

      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          {
            binding: 4,
            resource: complexImageBuffer
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(outputRealTexture.height, 1, 1);
      pass.end();

      this.device.queue.submit([encoder.finish()]);
    };

    doBeginPass();

    doRegularPass(input.inverse ? this.horizontalInversePipeline : this.horizontalPipeline);
    doRegularPass(input.inverse ? this.verticalInversePipeline : this.verticalPipeline);

    doEndPass();

    return {
      realTexture: outputRealTexture,
      imagTexture: outputImagTexture
    };
  }
}