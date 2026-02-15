'''
COMP9418 Assignment 2
Building a model to predict actions based on sensor data.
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

# Load building floorplan
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "../model/floorplan.json")

with open(file_path, "r") as f:
    floorplan = json.load(f)

# Build dynamic bayesian network 
class DBN:
    def __init__(self, floorplan):
        self.floorplan = floorplan
        self.rooms = [r for r in floorplan if r.startswith('r')]
        self.graph = self.build_structure()
        self.cpds = {}
        self.sensor_weights = {}

    def build_structure(self):
        structure = {}

        for room in self.rooms:
            # Temporal dependencies
            occ_t = f"O_{room}_t"
            occ_tm1 = f"O_{room}_t-1"
            structure[occ_t] = [occ_tm1]

            # Sensor dependencies
            sensors = self.floorplan[room]
            for sensor_type, sensor_ids in sensors.items():
                for sensor_id in sensor_ids:
                    sensor_node = f"{sensor_id}_t"
                    structure[sensor_node] = [occ_t]
        return structure

    # Estimate transition probabilities for binary occupancy states P(O_t | O_t-1) from input training data
    def estimate_transition_cpd(self, data, room):
        prev = data[f"{room}_prev"].values
        curr = data[room].values
        counts = np.zeros((2, 2)) 

        for p, c in zip(prev, curr):
            if p in [0, 1] and c in [0, 1]:
                counts[c, p] += 1

        probs = counts / counts.sum(axis = 0, keepdims = True)
        cpd = {
            (0,): probs[:, 0],  # O_t-1 = 0
            (1,): probs[:, 1]   # O_t-1 = 1
        }
        self.cpds[f"O_{room}_t"] = cpd

    # Estimate emission probabilities for sensor states given occupancy states, P(Sensor = s | O)
    def estimate_emission_cpd(self, sensor_vals, occ_vals, sensor_name, sensor_states):
        num_states = len(sensor_states)
        counts = np.zeros((num_states, 2)) 

        for s_val, o_val in zip(sensor_vals, occ_vals):
            if o_val in [0, 1] and s_val in sensor_states:
                index = sensor_states.index(s_val)
                counts[index, o_val] += 1

        probs = counts / counts.sum(axis = 0, keepdims = True)
        cpd = {
            (0,): probs[:, 0],  # P(S | O = 0)
            (1,): probs[:, 1]   # P(S | O = 1)
        }
        self.cpds[f"{sensor_name}_t"] = cpd

    # Estimate sensor weights based on accuracy from training data
    def estimate_sensor_weights(self, data, sensor_states_map):
        for room in self.rooms:
            occ_binary = (data[room] >= 1).astype(int) 
            for sensor_type, sensor_ids in self.floorplan[room].items():
                for sensor_id in sensor_ids:
                    if sensor_id not in data.columns:
                        continue

                    sensor_vals = data[sensor_id]
                    # sensors with binary values
                    if set(sensor_states_map.get(sensor_id, [])) == {0, 1}:  
                        sensor_binary = sensor_vals.astype(int)
                    # sensors with count values
                    else: 
                        sensor_binary = (sensor_vals >= 1).astype(int)

                    correct = (sensor_binary == occ_binary).sum()
                    total = len(sensor_vals)
                    accuracy = correct / total if total > 0 else 0.5
                    self.sensor_weights[sensor_id] = accuracy

    # Train the model on given training data and sensor data
    def train(self, data, sensor_states_map):
        for room in self.rooms:
            if f"{room}_prev" not in data.columns:
                data[f"{room}_prev"] = data[room].shift(1).fillna(0).astype(int)
            data[room] = data[room].apply(lambda x: 1 if x >= 1 else 0)
            self.estimate_transition_cpd(data, room)

            for sensor_type, sensor_ids in self.floorplan[room].items():
                for sid in sensor_ids:
                    if sid in data.columns:
                        sensor_vals = data[sid]
                        occ_vals = data[room]
                        states = sensor_states_map.get(sid, [0, 1]) 
                        self.estimate_emission_cpd(sensor_vals, occ_vals, sid, states)

        self.estimate_sensor_weights(data, sensor_states_map)

    # Infer the occupancy state of a room given sensor evidence
    def infer_room_occupancy(self, prior, sensor_evidence, room):
        occ_var = f"O_{room}_t"
        trans_cpd = self.cpds[occ_var]

        emission_cpts = {}
        for sensor_type, sensor_ids in self.floorplan[room].items():
            for sid in sensor_ids:
                sid_key = f"{sid}_t"
                if sid_key in self.cpds:
                    emission_cpts[sid] = self.cpds[sid_key]

        posterior = np.zeros(2)
        for curr in [0, 1]:
            prob = 0.0
            for prev in [0, 1]:
                trans_prob = trans_cpd[(prev,)][curr]
                emit_prob = 1.0
                for sid, val in sensor_evidence.items():
                    if val is None or sid not in emission_cpts:
                        continue
                    states = list(range(len(emission_cpts[sid][(curr,)])))
                    if val in states:
                        weight = self.sensor_weights.get(sid, 1.0)
                        emit_prob *= emission_cpts[sid][(curr,)][val] ** weight
                prob += prior[prev] * trans_prob * emit_prob
            posterior[curr] = prob

        posterior_sum = posterior.sum()
        return posterior / posterior_sum if posterior_sum > 0 else np.array([0.5, 0.5])

    def save(self, path):
        # Convert tuple keys to strings for JSON serialization
        serializable_cpds = {}
        for var, cpd in self.cpds.items():
            serializable_cpd = {}
            for k, v in cpd.items():
                key_str = str(k)  # Convert tuple to string
                serializable_cpd[key_str] = v.tolist() if isinstance(v, np.ndarray) else v
            serializable_cpds[var] = serializable_cpd
        with open(path, 'w') as f:
            json.dump(serializable_cpds, f)

    def load(self, path):
        with open(path, 'r') as f:
            raw_cpds = json.load(f)
        self.cpds = {}
        for var, cpd in raw_cpds.items():
            new_cpd = {}
            for k, v in cpd.items():
                # Convert string key back to tuple if needed
                if k.startswith("(") and k.endswith(",)"):
                    tuple_key = (int(k[1:-2]),)
                elif k.startswith("(") and k.endswith(")"):
                    tuple_key = tuple(map(int, k[1:-1].split(',')))
                else:
                    tuple_key = k
                new_cpd[tuple_key] = np.array(v)
            self.cpds[var] = new_cpd



# Training
# Load preprocessed data
data = pd.read_csv("model/preprocessed_data.csv", index_col = 0)

# Map sensor IDs to their possible states
sensor_states_map = {}
# Max cap for number of people detected (states)
max_sensor_states = 50

# Motion sensors
for i in range(1, 7):
    sensor_states_map[f'motion_sensor{i}'] = [0, 1]
# Door sensors 
for i in range(1, 11):
    sensor_states_map[f'door_sensor{i}'] = list(range(max_sensor_states + 1)) 
# Camera sensors
for i in range(1, 5):
    sensor_states_map[f'camera_sensor{i}'] = list(range(max_sensor_states + 1))
# Wi-Fi sensors
for i in range(1, 7):
    sensor_states_map[f'wifi_sensor{i}'] = [0, 1]
# Robot sensors — we only use the person count
sensor_states_map['robot1_count'] = list(range(max_sensor_states + 1))
sensor_states_map['robot2_count'] = list(range(max_sensor_states + 1))


# Build and train model
dbn = DBN(floorplan)
dbn.train(data, sensor_states_map)
dbn.save("../trained_cpds.json")
