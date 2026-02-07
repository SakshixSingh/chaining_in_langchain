//js code to implement parallel chain

import dotenv from "dotenv"
import path from "path";
import { fileURLToPath } from "url";
import { initChatModel } from "langchain/chat_models/universal";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableParallel } from "@langchain/core/runnables";


//env configuration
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

//parser
const parser=new StringOutputParser();


const factPrompt = new PromptTemplate({
  inputVariables: ["topic"],
  template: "Give five interesting short facts about: {topic}",
});


const definitionPrompt = new PromptTemplate({
  inputVariables: ["topic"],
  template: "Give a concise definition of: {topic}",
});


const useCasePrompt = new PromptTemplate({
  inputVariables: ["topic"],
  template: "What is a real-world use case of: {topic}?",
});

const parallelChain = RunnableParallel.from({
  facts: factPrompt.pipe(model).pipe(parser),
  definition: definitionPrompt.pipe(model).pipe(parser),
  use_case: useCasePrompt.pipe(model).pipe(parser),
});


const result = await parallelChain.invoke({
  topic: "Artificial Intelligence",
});


console.log("\n Facts:\n", result.facts);
console.log("\n Definition:\n", result.definition);
console.log("\n Use Case:\n", result.use_case);





