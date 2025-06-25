from pymongo import MongoClient

client = MongoClient("mongodb+srv://mehulxy21:bETCO7iP1hYl0924@amazondb.6ploi6k.mongodb.net/")
db = client["rag_chat_history"]
print("Databases:", client.list_database_names())