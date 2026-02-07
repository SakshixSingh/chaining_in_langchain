
// js code to implement simple chain 

import dotenv from "dotenv"
import path from "path";
import { fileURLToPath } from "url";
import { initChatModel } from "langchain/chat_models/universal";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";


const __dirname = path.dirname(fileURLToPath(import.meta.url));
dotenv.config({ path: path.resolve(__dirname, ".env") });



const model = await initChatModel(
  "groq:llama-3.1-8b-instant",
  {
    apiKey: process.env.GROQ_API_KEY,
    temperature: 0.1,
    maxTokens: 1000,
  }
);

const prompt = new PromptTemplate({
  template: "Explain me {topic} in easy language.",
  inputVariables: ["topic"],
});

const parser = new StringOutputParser();

const chain = prompt.pipe(model).pipe(parser);


const result = await chain.invoke({
  topic: "Generative AI",
});

console.log(result);