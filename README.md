# ₍^. .^₎⟆ FFT Image Distorter

[![Deploy static content to Pages](https://github.com/zuccanium/fft-image-distorter/actions/workflows/deploy.yaml/badge.svg)](https://github.com/zuccanium/fft-image-distorter/actions/workflows/deploy.yaml)

this is a tool that uses WebGPU to add distortion to the frequency-domain representation of an image before it's converted back into the time domain.

it uses [Bluestein's FFT algorithm (chirp Z-transform algorithm)](https://en.wikipedia.org/wiki/Chirp_Z-transform) to work on images of non-power-of-two dimensions, and it uses the [decimation-in-time butterfly algorithm](https://developer.nvidia.com/gpugems/gpugems2/part-vi-simulation-and-numerical-algorithms/chapter-48-medical-image-reconstruction) to work on the GPU in O(log n) time.

# examples
| input | output |
| :---- | :----  |
| <img width="1669" height="939" alt="beachphoto" src="https://github.com/user-attachments/assets/5b9023d5-c9eb-4820-8a0d-c74d344e55dc" /> | <img width="1669" height="939" alt="beachdistortionagain2" src="https://github.com/user-attachments/assets/b213b896-4bbc-4c94-9249-46980c5f2265" /> |


# running
you do either of the following:
- go to the [website](https://zuccanium.github.io/fft-image-distorter/) for this repository to run it in your browser.
- clone the repo and manually tweak the content of the main.ts file in the CLI directory for granular control, running with the ``npm run dev`` script (this will be reworked eventually).
