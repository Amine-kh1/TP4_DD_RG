package ma.emsi.khabot.tp4;

import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;
import dev.langchain4j.service.AiServices;

public class TestTranformationQuestion {

    public static void main(String[] args) {
        ChatModel model = RagNaif.creerModele();
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        ContentRetriever contentRetriever = RagNaif.creerRecuperateur("rag.pdf", embeddingModel);

        Assistant sansTransformation = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .contentRetriever(contentRetriever)
                .build();

        RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .contentRetriever(contentRetriever)
                .queryTransformer(new CompressingQueryTransformer(model))
                .build();

        Assistant avecTransformation = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();

        System.out.println("Sans transformation");
        poserLesQuestions(sansTransformation);
        System.out.println("Avec transformation");
        poserLesQuestions(avecTransformation);
    }

    private static void poserLesQuestions(Assistant assistant) {
        String question1 = "Qu'est-ce que le fine-tuning ?";
        String question2 = "Dans le support de cours fourni, à quoi c'est comparé ?";
        System.out.println("Question : " + question1);
        System.out.println("Assistant : " + assistant.chat(question1));
        System.out.println("Question : " + question2);
        System.out.println("Assistant : " + assistant.chat(question2));
    }
}
