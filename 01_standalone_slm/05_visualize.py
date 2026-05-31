import matplotlib.pyplot as plt

# Lists to store metrics for plotting
epoch_losses = []

print("Starting training loop...")
model.train()
for epoch in range(5):
    total_loss = 0
    for batch in dataloader:
        inputs = batch.to(device)
        optimizer.zero_grad()
        
        outputs = model(inputs, labels=inputs)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    average_epoch_loss = total_loss / len(dataloader)
    epoch_losses.append(average_epoch_loss)
    print(f"Epoch {epoch+1} Complete. Average Loss: {average_epoch_loss:.4f}")

# --- VISUALIZATION BLOCK ---
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o', color='b', label='Training Loss')
plt.title('SLM Training Loss Curve')
plt.xlabel('Epochs')
plt.ylabel('Loss Value')
plt.grid(True)
plt.legend()
plt.show()