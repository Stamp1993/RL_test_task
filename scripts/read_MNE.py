from pathlib import Path
import glob
import numpy as np
import mne
from sklearn.model_selection import train_test_split


DATA_DIR = Path("task/data")


def to_numpy(dataset):
    x = dataset.data.numpy().astype(np.uint8)
    y = dataset.targets.numpy().astype(np.int64)
    return x, y

def get_filenames():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    set_files = glob.glob(str(DATA_DIR / "*" / "*.set"))
    print(set_files)
    # Keep only non-preprocessed files
    set_files = [item for item in set_files if 'weighted.set' in item]


    # Sort .set files based on subject ID
    sub_ids = [int(Path(item).parent.name) for item in set_files]


    print(len(set_files), '.set files:')


    return set_files 

def break_raw_into_epochs(raw, tmin=-0.2, tmax=0.8):
    events, event_id = mne.events_from_annotations(raw)
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=(tmin, 0),
        preload=False,          # no need to load data for counting
        reject=None,            # IMPORTANT: do not drop anything here
        event_repeated="merge",
    )

    subject_events = []
    for t in range(1,6):
        for s in range(1,6):
          subject_events.append(epochs[f'{t}{s}'].get_data(picks=['Pz']))


    subject_events = np.array(subject_events, dtype=object)
    #print(subject_events.shape)

    return subject_events

def select_target_nontarget(subject_events):
    print(subject_events.shape)
    targ = subject_events[[0, 6, 12, 18, 24]]
    print(targ.shape)
    
    # Concatenate all target epochs for the participant into one collection (no reshaping)
    target_epochs = []
    for epoch in targ:
        
        if epoch is not None:
            print(epoch.shape)
            target_epochs.append(epoch)  # Append each epoch as a 1D array
    
    target_combined = np.concatenate(target_epochs, axis=0)  # Concatenate to form a 2D array

    # Select non-target epochs (all other indices)
    non_target_indices = [i for i in range(subject_events.shape[0]) if i not in (0, 6, 12, 18, 24)]
    nontarg = subject_events[non_target_indices]

    # Concatenate all non-target epochs for the participant into one collection (no reshaping)
    nontarget_epochs = []
    for epoch in nontarg:
        if epoch is not None:
            nontarget_epochs.append(epoch)  # Append each epoch as a 1D array
    nontarget_combined = np.concatenate(nontarget_epochs, axis=0)  # Concatenate to form a 2D array


    # Remove the middle dimension (squeeze the shape)
    target_combined = np.squeeze(target_combined)
    nontarget_combined = np.squeeze(nontarget_combined)



    return target_combined, nontarget_combined

def train_test_split_events(target_events, nontarget_events, test_size=0.2, random_state=42):

    X = np.concatenate((target_events, nontarget_events), axis=0)
    y = np.concatenate((np.ones(len(target_events)), np.zeros(len(nontarget_events))), axis=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test

def main():
    set_files  = get_filenames()
    datasets = [mne.io.read_raw_eeglab(file, preload=True) for file in set_files]
    all_subject_events = [break_raw_into_epochs(dataset) for dataset in datasets]
    all_subject_events = np.array(all_subject_events, dtype=object)
    all_target_events = []
    all_nontarget_events = []

    for i, subject_events in enumerate(all_subject_events):
        target_events, nontarget_events = select_target_nontarget(subject_events)
        all_target_events.append(target_events)
        all_nontarget_events.append(nontarget_events)

    all_target_events = np.array(all_target_events, dtype=object)
    all_nontarget_events = np.array(all_nontarget_events, dtype=object)
    #print("Shape of all_target_events:", all_target_events.shape)
    #print("Shape of all_nontarget_events:", all_nontarget_events.shape)

    for i, subject_target, subject_nontarget in zip(range(len(all_subject_events)), all_target_events, all_nontarget_events):
        X_train, X_test, y_train, y_test = train_test_split_events(subject_target, subject_nontarget)
        print(X_train.dtype, X_train.shape)
        print(type(X_train[0]))
        np.save(DATA_DIR / f"subject_{i+1}_train_x.npy", X_train.astype(np.float32))
        np.save(DATA_DIR / f"subject_{i+1}_train_y.npy", y_train.astype(np.float32))
        np.save(DATA_DIR / f"subject_{i+1}_test_x.npy", X_test.astype(np.float32))
        np.save(DATA_DIR / f"subject_{i+1}_test_y.npy", y_test.astype(np.float32))

if __name__ == "__main__":
    main()