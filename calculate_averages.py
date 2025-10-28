
import re

data = """
[Paste your 5 timing runs here]
"""

conv_pattern = r"Conv2D.*:\s+([\d.]+)\s+seconds"
fc_pattern = r"FC.*:\s+([\d.]+)\s+seconds"

conv_times = re.findall(conv_pattern, data)
fc_times = re.findall(fc_pattern, data)

if conv_times:
    
    for layer in range(5):
        layer_times = [float(conv_times[i*5 + layer]) for i in range(5)]
        avg = sum(layer_times) / len(layer_times)
        print(f"Conv2D Layer {layer+1}: {avg:.6f} seconds (avg)")

print()

if fc_times:
    
    for layer in range(2):
        layer_times = [float(fc_times[i*2 + layer]) for i in range(5)]
        avg = sum(layer_times) / len(layer_times)
        print(f"FC Layer {layer+1}: {avg:.6f} seconds (avg)")
