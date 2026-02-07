//js code to implement conditional chaining

import dotenv from "dotenv"
import path from "path";
import { fileURLToPath } from "url";
import { initChatModel } from "langchain/chat_models/universal";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableLambda, RunnableBranch } from "@langchain/core/runnables";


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


const parser = new StringOutputParser();


//summary prommpt
const summaryPrompt = new PromptTemplate({
  inputVariables: ["text"],
  template: "Summarize the following text briefly:\n\n{text}",
});

//Extend prompt
const extendPrompt = new PromptTemplate({
  inputVariables: ["text"],
  template: "Extend the idea in the following long text:\n\n{text}",
});

const summaryChain = summaryPrompt.pipe(model).pipe(parser);
const extendChain = extendPrompt.pipe(model).pipe(parser);


const isLongText = new RunnableLambda({
  func: (input) => {
    return typeof input?.text === "string" &&
           input.text.split(" ").length > 50;
  },
});

const conditionalChain = new RunnableBranch({
  branches: [
    [isLongText, summaryChain],
  ],
  default: extendChain,
});


const textInput = {
  text: "Machine learning is a field of artificial intelligence that uses statistical techniques to give computer systems the ability to learn from data.",
};

const result = await conditionalChain.invoke(textInput);

console.log(result);