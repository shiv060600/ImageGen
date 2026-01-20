import logging
import pathlib
import sys
logger = logging.getLogger(__name__)

def main():
    pass


if __name__ == "__main__":
    logging.basicConfig(
        level = logging.INFO,
        handlers = [
            logging.FileHandler(pathlib.Path("../logs/main.log")),
            logging.StreamHandler(sys.stdout)
            ])
    main()
    
