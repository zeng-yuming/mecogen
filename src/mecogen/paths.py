import os


def data_dir():
    return os.environ.get("MECOGEN_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))


def data_file(name):
    p = os.path.join(data_dir(), name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found; set MECOGEN_DATA to the directory holding the processed data")
    return p
