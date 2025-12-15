from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Step 3: Choosing a model
model_name = "facebook/blenderbot-400M-distill"

# Step 4: Fetch model and initialize tokenizer
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 5.1: Conversation history
conversation_history = []

print("Chatbot pronto! Digite 'sair' para encerrar.\n")

# Step 6: Repeat (loop de conversa)
while True:
    # Step 5.3: Fetch prompt from user
    input_text = input("Você: ").strip()

    if input_text.lower() in ["sair", "exit", "quit"]:
        print("Chatbot: Até mais!")
        break

    # Step 5.2: Encode conversation history
    history_string = "\n".join(conversation_history)

    # Step 5.4: Tokenization of user prompt and chat history
    inputs = tokenizer.encode_plus(history_string, input_text, return_tensors="pt")

    # Step 5.5: Generate output from the model
    outputs = model.generate(**inputs)

    # Step 5.6: Decode output
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    print("Chatbot:", response)

    # Update conversation history
    conversation_history.append(input_text)
    conversation_history.append(response)
