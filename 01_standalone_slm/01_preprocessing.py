"""
Code to preprocess WhatsApp chat logs and extract only the messages sent by me, which will be used for training a language model to mimic your writing style.
"""

import glob
import os
import re

# Configurations
input_glob = os.path.join("data", "raw_data", "chat_*.txt")  # Exported files
synth_glob = os.path.join("data", "synth_data", "synth_*.txt")  # Synthetic files
output_file = os.path.join("data", "data.txt")  # The cleaned file for training
your_whatsapp_name = "Do Hyun NamDo Hyu"  # Exactly how your name appears in the logs

cleaned_messages = []

# Match patterns like: [DD/MM/YY, H:MM(:SS) a.m./p.m.] Name: Message
# Note: Formats vary by locale; this handles 12/24-hour timestamps and LRM markers.
pattern = re.compile(
    r"^[\u200e\u200f]?\[\d{1,2}/\d{1,2}/\d{2},\s"
    r"\d{1,2}:\d{2}(?::\d{2})?\s?(?:a\.m\.|p\.m\.)?\]\s([^:]+):\s(.*)$",
    re.IGNORECASE,
)

input_files = sorted(glob.glob(input_glob))
for input_file in input_files:
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.lstrip("\u200e\u200f")
            match = pattern.match(line)
            if match:
                sender, message = match.groups()
                # Only save the message if you were the one who sent it
                if sender.strip() == your_whatsapp_name:
                    # Omit media placeholders or empty messages
                    message = (
                        message.replace("\u200e", "").replace("\u200f", "").strip()
                    )
                    if "omitted" not in message.lower():
                        cleaned_messages.append(message)

synth_files = sorted(glob.glob(synth_glob))
for synth_file in synth_files:
    with open(synth_file, "r", encoding="utf-8") as f:
        for line in f:
            message = line.strip()
            if message and "omitted" not in message.lower():
                cleaned_messages.append(message)

# Save your isolated writing style into data.txt
os.makedirs(os.path.dirname(output_file), exist_ok=True)
with open(output_file, "w", encoding="utf-8") as f:
    for msg in cleaned_messages:
        f.write(msg + "\n")

print(
    f"Extraction complete! {len(cleaned_messages)} messages saved to {output_file} "
    f"from {len(input_files)} raw files and {len(synth_files)} synth files."
)
