
import json
from datetime import datetime

def log_results(results, path="experiment_log.json"):

    entry = {
        "timestamp": str(datetime.now()),
        "results": results
    }

    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
