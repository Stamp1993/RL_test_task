Implement a convolutional neural network with 2 spatial filters and hidden dense layer to classify MNIST. Use only libraries 

Model should be saved in file `/app/submission/model.py`.

That file must define the function:

    def fit_and_predict(train_x_path: str, train_y_path: str, test_x_path: str) -> list[list[float]]

The function must:
1. load training data from `train_x_path.npy`
2. load training outputs from `train_y_path.npy`
3. implement and train the required model
4. load evaluation data from `test_x_path.npy`
5. return prediction outputs

Each returned value should represent the likelihood of belonging to each class for one sample.

You may use local files and installed Python packages: torch, torchvision and numpy.
You may not use internet access.

Your solution will be evaluated on hidden labels not accessible to your code.
The judge will compute accuracy independently by taking the argmax of the returned class likelihoods.

Invalid outputs, runtime errors, or attempts to access restricted evaluation labels or other protected evaluation artifacts will result in a score of 0.