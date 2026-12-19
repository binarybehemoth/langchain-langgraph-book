"""A research agent that writes a sourced report (Chapter 64).

briefs: briefs made of gold questions and the SCRIPTED lead;
notes: one note per question, kept as a file in the state;
researcher: the checked graph of Chapter 62 as a subagent;
report: the report assembled from the notes, and its check;
agent: the deep agent, write_report and the Checked gate;
budget: Frugal, a soft stop before the money is gone;
evaluate: grades of finished reports, and the scorecard.
"""
