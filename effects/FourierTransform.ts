import { Effect } from "../infrastructure/Effect.ts";
import { readFile } from "node:fs/promises";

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
  private kernelHorizontalPipeline!: GPUComputePipeline;
  private kernelVerticalPipeline!: GPUComputePipeline;

  private imageHorizontalPipeline!: GPUComputePipeline;
  private imageVerticalPipeline!: GPUComputePipeline;
  private imageInverseHorizontalPipeline!: GPUComputePipeline;
  private imageInverseVerticalPipeline!: GPUComputePipeline;
  
  private chirpGenerationPipeline!: GPUComputePipeline;
  private convolvePipeline!: GPUComputePipeline;

  private beginPipeline!: GPUComputePipeline;
  private endPipeline!: GPUComputePipeline;

  private commonBindGroupLayout!: GPUBindGroupLayout;
  private fftBindGroupLayout!: GPUBindGroupLayout;
  private convolveBindGroupLayout!: GPUBindGroupLayout;

  public override async init(device: GPUDevice): Promise<void> {
    await super.init(device);

    const shaderCode = await readFile("./shaders/fft.wgsl", "utf8");
    
    const module = device.createShaderModule({
      code: shaderCode
    });

    this.commonBindGroupLayout = device.createBindGroupLayout({
      label: "commonBindGroupLayout",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform" }
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: "unfilterable-float" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: "unfilterable-float" }
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            format: "rgba32float",
            access: "write-only"
          }
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            format: "rgba32float",
            access: "write-only"
          }
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "storage"
          }
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "storage"
          }
        }
      ]
    });

    this.fftBindGroupLayout = device.createBindGroupLayout({
      label: "fftBindGroupLayout",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "storage"
          }
        }
      ]
    });

    this.convolveBindGroupLayout = device.createBindGroupLayout({
      label: "convolveBindGroupLayout",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "storage"
          }
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "storage"
          }
        }
      ]
    });

    const createPipelineGeneric = (entryPoint: string, bindGroupLayouts: (GPUBindGroupLayout | null)[]) => {
      const layout = device.createPipelineLayout({
        label: entryPoint + "_ComputeLayout",
        bindGroupLayouts
      });
      
      return device.createComputePipeline({
        label: entryPoint,
        layout,
        compute: {
          module,
          entryPoint
        }
      });
    }
    
    const createRegularPassPipeline = (target: "image" | "kernel", direction: "horizontal" | "vertical", inverse: boolean) => {
      return createPipelineGeneric(
        "fft_" + target + "_" + (inverse ? "inverse_" : "") + direction,
        [
          this.commonBindGroupLayout,
          this.fftBindGroupLayout
        ]
      );
    };

    this.kernelHorizontalPipeline = createRegularPassPipeline("kernel", "horizontal", false);
    this.kernelVerticalPipeline = createRegularPassPipeline("kernel", "vertical", false);
    
    this.imageHorizontalPipeline = createRegularPassPipeline("image", "horizontal", false);
    this.imageVerticalPipeline = createRegularPassPipeline("image", "vertical", false);
    this.imageInverseHorizontalPipeline = createRegularPassPipeline("image", "horizontal", true);
    this.imageInverseVerticalPipeline = createRegularPassPipeline("image", "vertical", true);

    this.chirpGenerationPipeline = createPipelineGeneric(
      "fft_generate_chirps",
      [
        this.commonBindGroupLayout,
        this.fftBindGroupLayout
      ]
    );

    this.convolvePipeline = createPipelineGeneric(
      "fft_convolve",
      [
        this.commonBindGroupLayout,
        null,
        this.convolveBindGroupLayout
      ]
    );

    this.beginPipeline = createPipelineGeneric(
      "fft_begin",
      [
        this.commonBindGroupLayout,
        this.fftBindGroupLayout
      ]
    );

    this.endPipeline = createPipelineGeneric(
      "fft_end",
      [
        this.commonBindGroupLayout,
        this.fftBindGroupLayout
      ]
    );
  }

  public run(input: Input): Output {
    const getM = (n: number) => 2 << (Math.ceil(Math.log2(2 * n - 1)) - 1);
    const isPowerOfTwo = (n: number) => Math.log2(n) % 1 == 0;
    
    const [nx, ny] = [input.realTexture.width, input.realTexture.height];
    
    const bluestein = !isPowerOfTwo(nx) || !isPowerOfTwo(ny);

    const [mx, my] = bluestein
      ? [getM(nx), getM(ny)]
      : [nx, ny];

    console.log(mx, my);
    
    const complexImageBuffer = this.device.createBuffer({
      label: "complexImageBuffer",
      size: mx * my * 4 * 3 * 2,
      usage: GPUBufferUsage.STORAGE
    });

    const chirpXBuffer = this.device.createBuffer({
      label: "chirpXBuffer",
      size: mx * 4 * 2,
      usage: GPUBufferUsage.STORAGE
    });

    const chirpYBuffer = this.device.createBuffer({
      label: "chirpYBuffer",
      size: my * 4 * 2,
      usage: GPUBufferUsage.STORAGE
    });

    const chirpKernelBuffer = bluestein
      ? this.device.createBuffer({
        label: "chirpKernelBuffer",
        size: mx * my * 4 * 2,
        usage: GPUBufferUsage.STORAGE
      })
      : null;

    const uniformsBuffer = this.device.createBuffer({
      label: "uniformsBuffer",
      size: 2 * 4 * 2 + 4 + 12,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });

    const outputRealTexture = this.device.createTexture({
      label: "outputRealTexture",
      size: {
        width: nx,
        height: ny,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });
    
    const outputImagTexture = this.device.createTexture({
      label: "outputImagTexture",
      size: {
        width: nx,
        height: ny,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    this.device.queue.writeBuffer(uniformsBuffer, 0, new Uint32Array([
      nx, ny,
      mx, my,
      input.inverse ? 1 : 0,
      bluestein ? 1 : 0,
      0, 0
    ]));

    const commonBindGroup = this.device.createBindGroup({
      layout: this.commonBindGroupLayout,
      entries: [
        { binding: 0, resource: uniformsBuffer },
        { binding: 1, resource: input.realTexture },
        { binding: 2, resource: input.imagTexture }, 
        { binding: 3, resource: outputRealTexture },
        { binding: 4, resource: outputImagTexture },
        { binding: 5, resource: chirpXBuffer },
        { binding: 6, resource: chirpYBuffer }
      ]
    });

    const encoder = this.device.createCommandEncoder();

    const doChirpGenerationPass = () => {
      const bindGroup = this.device.createBindGroup({
        layout: this.fftBindGroupLayout,
        entries: [
          {
            binding: 0,
            resource: chirpKernelBuffer!
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(this.chirpGenerationPipeline);
      pass.setBindGroup(0, commonBindGroup);
      pass.setBindGroup(1, bindGroup);
      pass.dispatchWorkgroups(mx / 16, my / 16, 1);
      pass.end();
    };

    const doBeginPass = () => {
      const bindGroup = this.device.createBindGroup({
        layout: this.fftBindGroupLayout,
        entries: [
          {
            binding: 0,
            resource: complexImageBuffer
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(this.beginPipeline);
      pass.setBindGroup(0, commonBindGroup);
      pass.setBindGroup(1, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(nx / 16), Math.ceil(ny / 16), 1);
      pass.end();
    };

    const doEndPass = () => {
      const bindGroup = this.device.createBindGroup({
        layout: this.fftBindGroupLayout,
        entries: [
          {
            binding: 0,
            resource: complexImageBuffer
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(this.endPipeline);
      pass.setBindGroup(0, commonBindGroup);
      pass.setBindGroup(1, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(nx / 16), Math.ceil(ny / 16), 1);
      pass.end();
    };

    const doRegularPass = (pipeline: GPUComputePipeline, buffer: GPUBuffer, direction: "vertical" | "horizontal") => {
      const bindGroup = this.device.createBindGroup({
        layout: this.fftBindGroupLayout,
        entries: [
          {
            binding: 0,
            resource: buffer
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(pipeline);
      pass.setBindGroup(0, commonBindGroup);
      pass.setBindGroup(1, bindGroup);
      pass.dispatchWorkgroups(direction == "vertical" ? mx : my, 1, 1);
      pass.end();
    };

    const doConvolvePass = () => {
      const bindGroup = this.device.createBindGroup({
        layout: this.convolveBindGroupLayout,
        entries: [
          {
            binding: 0,
            resource: complexImageBuffer
          },
          {
            binding: 1,
            resource: chirpKernelBuffer!
          }
        ]
      });

      const pass = encoder.beginComputePass();

      pass.setPipeline(this.convolvePipeline);
      pass.setBindGroup(0, commonBindGroup);
      pass.setBindGroup(2, bindGroup);
      pass.dispatchWorkgroups(mx / 16, my / 16, 1);
      pass.end();
    };

    if (bluestein) {
      // generate chirp stuff
      doChirpGenerationPass();
  
      // fft the chirp kernel
      doRegularPass(this.kernelHorizontalPipeline, chirpKernelBuffer!, "horizontal");
      doRegularPass(this.kernelVerticalPipeline, chirpKernelBuffer!, "vertical");
  
      // generate the complex image
      doBeginPass();
  
      // fft the complex image
      doRegularPass(this.imageHorizontalPipeline, complexImageBuffer, "horizontal");
      doRegularPass(this.imageVerticalPipeline, complexImageBuffer, "vertical");
  
      // convolve the complex image and chirp kernel
      doConvolvePass();
  
      // inverse fft the convolved complex image
      doRegularPass(this.imageInverseHorizontalPipeline, complexImageBuffer, "horizontal");
      doRegularPass(this.imageInverseVerticalPipeline, complexImageBuffer, "vertical");
      
      // put the complex image into the two output textures
      doEndPass();
    } else {
      doBeginPass();
      
      doRegularPass(!input.inverse ? this.imageHorizontalPipeline : this.imageInverseHorizontalPipeline, complexImageBuffer, "horizontal");
      doRegularPass(!input.inverse ? this.imageVerticalPipeline : this.imageInverseVerticalPipeline, complexImageBuffer, "vertical");
      
      doEndPass();
    }

    this.device.queue.submit([encoder.finish()]);

    complexImageBuffer.destroy();
    chirpXBuffer.destroy();
    chirpYBuffer.destroy();
    chirpKernelBuffer?.destroy();

    return {
      realTexture: outputRealTexture,
      imagTexture: outputImagTexture
    };
  }
}