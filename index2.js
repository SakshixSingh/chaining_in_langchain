//js code to implement sequential chain

import dotenv from "dotenv"
import path from "path";
import { fileURLToPath } from "url";
import { initChatModel } from "langchain/chat_models/universal";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnablePassthrough , RunnableSequence} from "@langchain/core/runnables";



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


const explainTopic = new PromptTemplate({
  template: "Explain me {topic} in easy language.",
  inputVariables: ["topic"],
});

const summarizeTopic =new PromptTemplate({
    template: "Summarize {text} in 3 points.",
  inputVariables: ["text"],
});

const chain = RunnableSequence.from([
  explainTopic,     
  model,            
  parser,          

  RunnablePassthrough.assign({
    text: (output) => output,
  }),

  summarizeTopic,   
  model,            
  parser
]);

const result = await chain.invoke({
    topic:"generative ai"
})

console.log(result);





