"""Explicit evaluation group profiles; legacy defaults/active training jobs are untouched."""
CHEXFUSION_8_10_8 = {
 'head': (0,2,4,12,14,16,20,24),
 'medium': (1,3,5,6,8,9,10,13,15,22),
 'tail': (7,11,17,18,19,21,23,25),
}
OVERVIEW_9_11_6 = {
 'head': (0,2,4,6,12,14,16,20,24),
 'medium': (1,3,5,8,9,10,13,15,18,22,25),
 'tail': (7,11,17,19,21,23),
}
PROFILE='overview_train_prevalence_9_11_6'
