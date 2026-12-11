Implementation of some different types of INRs and some training code.

Currently there are implementations for Siren https://arxiv.org/abs/2006.0966 and for basic INR with position encoding.

Training is configurable through hydra .yaml files.

To install, run:

```
pip install -e .
```

in a new python environment

To run an example training, run the train.py file from inside the src/inr directory:

```
python train.py example/ --config_name test --img_path example/matilda2.jpg --output_dir example
```

This will create two new directories under `src/inr/example`, one called `logging` and one called `weights`

The logging directory will contain training and testing logs, and the weights path the best weights and the final weights for the training.


To generate an image after training and get the PSNR (which can be found in the logging directory, in the test log file after running), just set the test flag:

```
python train.py example/ --config_name test --img_path example/matilda2.jpg --output_dir example --test
```

once you run the script with the test flag set, an image will be placed under `example/imgs/test.jpg`, which was generated at original resolution from the trained INR.
