Nunchaku working only in 


or notes

python version must be 3.12.1
torch must be 2.9.1
Cuda must be 128


run using x64 native tools command prompt vs 2022
then run     C:\vs\nunchaku_venv\Scripts\activate

 - - - - - -- - - - -  - -- - - - - -- - - - -  -
afterwards we ran this for setup
(nunchaku_venv) C:\Program Files\Microsoft Visual Studio\2022\Community>set DISTUTILS_USE_SDK=1

(nunchaku_venv) C:\Program Files\Microsoft Visual Studio\2022\Community>set TORCH_CUDA_ARCH_LIST=9.0

(nunchaku_venv) C:\Program Files\Microsoft Visual Studio\2022\Community>set CUDAARCHS=90

(nunchaku_venv) C:\Program Files\Microsoft Visual Studio\2022\Community>set USE_NINJA=0

(nunchaku_venv) C:\Program Files\Microsoft Visual Studio\2022\Community>echo %DISTUTILS_USE_SDK%
1
lastly

(nunchaku_venv) C:\vs\nun\nunchaku>python run_z_image.py

then

(nunchaku_venv) C:\vs\nun\nunchaku>pip install -e . --no-build-isolation