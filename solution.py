'''
COMP9418 Assignment 2
This file is the example code to show how the assignment will be tested.

Name: Pengbo Niu        zID: z5420657

Name: (Emily) Zhi Zhen  zID: z5420397
'''

# Make division default to floating-point, saving confusion
from __future__ import division
from __future__ import print_function

# Allowed libraries 
import numpy as np
import pandas as pd
import scipy as sp
import scipy.special
import heapq as pq
import matplotlib as mp
import matplotlib.pyplot as plt
import math
from itertools import product, combinations
from collections import OrderedDict as odict
import collections
from graphviz import Digraph, Graph
from tabulate import tabulate
import copy
import sys
import os
import datetime
import sklearn
import ast
import re
import pickle
import json

# Additional imports for the assignment
from model.learn_model import DBN, max_sensor_states

###################################
# this global state variable demonstrates how to keep track of information over multiple 
# calls to get_action 
state = {
    "model_loaded": False,
    "dbn": None,
    "room_beliefs": {}  # prior beliefs for each room
}

def get_action(sensor_data):
    global state

    # Load model if not already done
    if not state["model_loaded"]:
        # Load floorplan
        script_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(script_dir, "model/floorplan.json")
        with open(file_path, "r") as f:
            floorplan = json.load(f)

        dbn = DBN(floorplan)
        dbn.load("trained_cpds.json") 

        state["dbn"] = dbn
        state["room_beliefs"] = {room: np.array([0.9, 0.1]) for room in dbn.rooms}
        state["model_loaded"] = True

    dbn = state["dbn"]
    room_beliefs = state["room_beliefs"]

    actions_dict = {}

    for room in dbn.rooms:
        # Prepare sensor evidence for this room
        sensor_evidence = {}
        for sensor_type, sensor_ids in dbn.floorplan[room].items():
            for sid in sensor_ids:
                if sid in sensor_data:
                    val = sensor_data[sid]
                    sensor_evidence[sid] = preprocess_sensor_value(sid, val)

        # Use prior and perform inference
        prior = room_beliefs.get(room, np.array([0.9, 0.1]))
        posterior = dbn.infer_room_occupancy(prior, sensor_evidence, room)
        room_beliefs[room] = posterior  # update for next time step

        # Decide light status
        prob_occupied = posterior[1]
        actions_dict[f"lights{room[1:]}"] = 'on' if prob_occupied > 0.25 else 'off'

    return actions_dict

# Helper functions
# Preprocess input sensor data 
def preprocess_sensor_value(sid, val):
    if val is None:
        return None
    if isinstance(val, str):
        return 1 if val in ['motion', 'device detected'] else 0
    if isinstance(val, tuple):
        return min(int(val[1]), max_sensor_states)  # for robots
    if isinstance(val, (int, float)):
        if "door" in sid or "camera" in sid or "robot" in sid:
            return min(int(val), max_sensor_states)
        return int(val)
    return val