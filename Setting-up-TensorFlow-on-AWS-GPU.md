# TensorFlow On AWS with GPU support

The following are notes for setting up an AWS instance with GPU support for TensorFlow.  This is accurate as of 3/19/2015, and things seem to change rapidly so YMMV.  This material was cribbed from the following sources which may be helpful:

* [https://github.com/saiprashanths/dl-setup](https://github.com/saiprashanths/dl-setup)
* [https://gist.github.com/erikbern/78ba519b97b440e10640](https://gist.github.com/erikbern/78ba519b97b440e10640)
* [https://github.com/BVLC/caffe/wiki/Install-Caffe-on-EC2-from-scratch-(Ubuntu,-CUDA-7,-cuDNN)](https://github.com/BVLC/caffe/wiki/Install-Caffe-on-EC2-from-scratch-(Ubuntu,-CUDA-7,-cuDNN))
* [http://tleyden.github.io/blog/2014/10/25/cuda-6-dot-5-on-aws-gpu-instance-running-ubuntu-14-dot-04/](http://tleyden.github.io/blog/2014/10/25/cuda-6-dot-5-on-aws-gpu-instance-running-ubuntu-14-dot-04/)

### Get an AWS GPU instance

Here is what I used: `g2.2xlarge` with ubuntu AMI `ubuntu-trusty-14.04-amd64-server-20160114.5 (ami-06116566)`.  During instance setup I increased the root partition from 8gb to 16gb.  You will need this to build (or you can build on the /mnt ebs partition).

`ssh` in and get ready to rumble!

### Get the basics

    sudo apt-get update
    sudo apt-get upgrade -y
    sudo apt-get install -y build-essential python-pip python-dev git python-numpy swig python-dev default-jdk zip zlib1g-dev

    sudo apt-get install -y linux-image-extra-virtual
    sudo reboot
    sudo apt-get install -y linux-source linux-headers-`uname -r`

### Get CUDA

google "cuda download" and find the link.  You'll want linux, x86_64, ubuntu, 14.04 if you are using the same ubuntu AMI I am.  The following assumes the version is 7.5.18.

    sudo su
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q -y
    apt-get -q -y -o Dpkg::Options::="--force-confdef" -o Dpkg::Options::="--force-confold" install linux-generic
    wget http://developer.download.nvidia.com/compute/cuda/7.5/Prod/local_installers/cuda-repo-ubuntu1404-7-5-local_7.5-18_amd64.deb

    dpkg -i cuda-repo-ubuntu1404-7-5-local_7.5-18_amd64.deb
    apt-get update -q -y
    apt-get install cuda -q -y
    echo ' /usr/local/cuda/lib64 /usr/local/cuda/lib' | tee -a /etc/ld.so.conf.d/cuda.conf > /dev/null
    exit

I think you need to update the init ramdisk and reboot:

    sudo update-initramfs -u
    sudo reboot

You should be able to run the following and get some outout:

    nvidia-smi

Add cuda to .bashrc

    echo "export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64" >> ~/.bashrc
    echo "export CUDA_HOME=/usr/local/cuda" >> ~/.bashrc
    echo "export PATH=\$PATH:/usr/local/cuda/bin" >> ~/.bashrc
    . ~/.bashrc

### Install CUDNN

Install the Cuda deep neural network library.  Download it from the nvidia site.  As of this writing it requires you to register  as a developer and fill out a survey.  Play along.  You will end up with a file like `cudnn-7.0-linux-x64-v4.0-prod.tgz `.  You want to install it over the `/usr/local/cuda` cuda installation.

    cd /usr/local
    sudo tar xzvf ~/cudnn-7.0-linux-x64-v4.0-prod.tgz 

### Install bazel

In order to build TensorFlow with "older" GPU support we need the Google opensource build tool bazel.  To install bazel we need java 8.  So first check what version of java you have by running `java -version`.  Most lilely its 1.7x.  To install java 8:

    add-apt-repository ppa:webupd8team/java
    sudo apt-get update
    sudo apt-get install oracle-java8-installer

Answer the installer questions with the defaults.  I make no warranties as to what part of your soul you are selling to Oracle by agreeing to the TOS.  Check again `java -version`.  Should be 1.8x.  Define JAVA_HOME in your .bashrc:

    echo “export JAVA_HOME=/usr/lib/jvm/java-8-oracle” >> ~/.bashrc
    . ~/.bashrc

Now on to bazel.  As of this writing we need bazel 0.1.4 exactly, which is a bit stale.  As of your reading, maybe its different!  Google it if this doesn't work.

    cd
    wget https://github.com/bazelbuild/bazel/releases/download/0.1.4/bazel-0.1.4-installer-linux-x86_64.sh
    chmod +x bazel-0.1.4-installer-linux-x86_64.sh 
    sudo ./bazel-0.1.4-installer-linux-x86_64.sh 
    
### Build TensorFlow

    git clone --recurse-submodules https://github.com/tensorflow/tensorflow
    cd tensorflow

The key thing to building TensorFlow is that we need to build with GPU support, and we need to build for "compute capability for 3.0", which is slightly older and is compatible with the generation of GPUs AWS currently has.  If you google there are lots of people asking for this, so support was unofficially added.  So configure as follows:

    TF_UNOFFICIAL_SETTING=1 ./configure

All of the questions can be answered with default except these two:

    Do you wish to build TensorFlow with GPU support? [y/N] y

    Please specify a list of comma-separated Cuda compute capabilities you want to build with.
    You can find the compute capability of your device at: https://developer.nvidia.com/cuda-gpus.
    Please note that each additional compute capability significantly increases your build time and binary size.
    [Default is: "3.5,5.2"]: 3.0

Now build and install (this will take 10-20 minutes)

    bazel build -c opt --config=cuda //tensorflow/cc:tutorials_example_trainer
    bazel build -c opt --config=cuda //tensorflow/tools/pip_package:build_pip_package
    bazel-bin/tensorflow/tools/pip_package/build_pip_package ~/tensorflow_pkg
    sudo pip install ~/tensorflow_pkg/tensorflow-0.7.1-cp27-none-linux_x86_64.whl

### Test with the MNIST tutorial

Use the mnist.py that is in this repo.  It is the moral equivalent of this [tensorflow tutorial](https://www.tensorflow.org/versions/r0.7/tutorials/mnist/pros/index.html).

    cd
    git clone https://github.com/gtoubassi/TensorFlowOnAWSwithGPU.git
    cd TensorFlowOnAWSwithGPU.git
    python mnist.py
    

It should spew 10 lines or so of boilerplate about firing up the GPU, and downloading the MNIST dataset.  It will then get down to business and start actually training with output like this:

    step 0, training accuracy 0.04
    step 100, training accuracy 0.86
    step 200, training accuracy 0.9
    step 300, training accuracy 0.86

The lines should print every 1-2 seconds.  If you give it 5 minutes to train (it needs to get to step 20000) it will print out `test accuracy 0.9924` or so.  Pretty awesome for a <100 line script!  To make sure you are getting the full power of the GPU, try running the script on the cpu (not gpu):

    python mnist.py --force-cpu
    
Although it will spew the same business about firing up the GPU the actual computations are instructed to be on the cpu, so you will see each batch printed out every 15 seconds instead of 1.5 seconds.  So about 10x faster (kinda surprised its not even more).

### Troubleshooting

Note that on AWS I find that about 30% of the time when I fire up a new instance with the above image I get ksoftirqd pegged at 100% when I start trying to run TensorFlow on the GPU.  I haven't root caused it, but it seems [https://devtalk.nvidia.com/default/topic/880246/cuda-setup-and-installation/cuda-7-5-unstable-on-ec2-/post/4777082/#4777082).  I just keep launching until I get one that works.