# Third-party code and data

None of these projects is copied into this repository, except for the adapted loop noted below.

| Project | Commit | License | Used for |
|---|---|---|---|
| [Dynamic3DGaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians) | `7dbbd4d` | MIT; `external.py` under the Gaussian-Splatting License | training step, losses, dataset |
| [diff-gaussian-rasterization-w-depth](https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth) | `cb65e4b` | Gaussian-Splatting License (non-commercial) | renderer |
| [TaoGS](https://github.com/HiFi-Human/TaoGS) | `4f7bb76` | Gaussian-Splatting License (non-commercial) | appearance-stage emulation |
| [3DGStream](https://github.com/SJoJoK/3DGStream) | `747ddfe` | MIT; its rasterizer has its own license | 3DGStream emulation |
| [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) | `3daa6e5` | see its repository | 3DGStream emulation |

`experiments/gstream/emulate.py` adapts the training loop of 3DGStream:

```
MIT License

Copyright (c) 2024 Jac Sun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
