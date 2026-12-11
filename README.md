Implementation of some different types of INRs and some training code.

Currently there are implementations for Siren https://arxiv.org/abs/2006.0966 and for basic INR with position encoding.

Training is configurable through hydra .yaml files.

To run an example training, run the train.py file from inside the src/inr directory:

```
python train.py example/ --config_name test --img_path example/big_tree.ppm --output_dir example
```

and to generate an image and get the PSNR in logs, just set the test flag:

```
python train.py example/ --config_name test --img_path example/big_tree.ppm --output_dir example --test
```
