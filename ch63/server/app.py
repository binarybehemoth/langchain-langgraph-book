"""The desk as the Agent Server loads it."""
from ch63.desk.agent import build

graph = build(remember=True)   # the server brings store, saver
