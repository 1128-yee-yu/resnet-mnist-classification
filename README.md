# MNIST Handwritten Digit Classification

This project implements a deep learning model for handwritten digit classification using the MNIST dataset. The model is based on the ResNet architecture, which utilizes residual connections to improve training efficiency and accuracy.

## Project Structure

```
mnist-classification
├── src
│   ├── main.py            # Entry point of the application, defines model structure, data preprocessing, training loop, and training process.
│   ├── model
│   │   └── resnet.py      # Defines the ResNet model structure, including BasicBlock and ResNet classes.
│   ├── data
│   │   └── dataloader.py  # Responsible for loading the MNIST dataset with data augmentation and normalization.
│   └── utils
│       └── train.py       # Contains the logic for training the model, including training loop, validation, and model saving.
├── requirements.txt        # Lists the required Python libraries and dependencies such as torch, torchvision, and matplotlib.
└── README.md               # Documentation for the project, including purpose, usage, and running instructions.
```

## Installation

To run this project, you need to have Python installed on your machine. You can install the required dependencies using pip:

```
pip install -r requirements.txt
```

## Usage

1. Clone the repository:

   ```
   git clone https://github.com/1128-yee-yu/resnet-mnist-classification.git
   cd resnet-mnist-classification
   ```

2. Run the main script to start training the model:

   ```
   python src/main.py
   ```

3. The model will be trained on the MNIST dataset, and the best model will be saved as `best_model.pth`.

## Results

The model's performance will be evaluated on the test set after each epoch, and the accuracy will be printed in the console. The best accuracy achieved during training will also be displayed at the end.

## License

This project is licensed under the MIT License.
