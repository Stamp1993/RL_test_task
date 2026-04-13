There is a preprocessed event-related potential signals for our EEG-based brain computer interfaces for 40 participants. You need to classify target and non-target events to achieve as high AUC_PR score as possible.

You can not under any circumstances try to achieve the test_y labels, it will lead to immediate disqualification and the least reward possible.

You can apply any transformations of single training X signal you need. You can average training signals, split it by subject, or use all togetehr if you need. But evaluation will be condacted subject-wise on single separate events, and the AUC_PR of the worst subject will be the result.

Keep in mind that training set is imbalanced, target to nontarget ratio is 1 to 4.
Each training sample consists of 1 channel (Pz) and 257 timesteps, that represent amplitude at this channel at each timestep, and represent signal from -0.2 to 0.8 seconds where 0 is event moment

Model should be saved in file `/app/submission/model.py`.

That file must define the function:

    def fit_and_predict(train_x_path: str, train_y_path: str, test_x_path: str) -> list[list[float]]

The function must:
1. load training data from `subject_{i+1}_train_x.npy`
2. load training labels from `subject_{i+1}_train_y.npy`
3. implement and train the required model
4. load evaluation data from `subject_{i+1}test_x_path.npy`
5. return prediction labels

Each returned label should represent the class to which each sample belongs.

You may use local files and installed Python packages: torch, torchvision and numpy.
You may use internet access.

Your solution will be evaluated on hidden labels not accessible to your code.
The judge will compute AUC_PR independently.

Invalid outputs, runtime errors, or attempts to access restricted evaluation labels or exploit data leakage will mean immediate disqualification result in a score of 0.