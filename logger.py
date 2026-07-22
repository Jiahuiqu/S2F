import logging

def get_logger(logger_name='base', log_level=logging.INFO, log_file=None):

    logger = logging.getLogger(logger_name)
    # if the logger has been initialized, just return it
    if logger.hasHandlers():
        return logger

    format_str = '%(asctime)s - %(levelname)s: %(message)s'
    logging.basicConfig(format=format_str, level=log_level)
    # rank, _ = get_dist_info()
    # if rank != 0:
    #     logger.setLevel('ERROR')
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, 'w')
        file_handler.setFormatter(logging.Formatter(format_str))
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)

    return logger