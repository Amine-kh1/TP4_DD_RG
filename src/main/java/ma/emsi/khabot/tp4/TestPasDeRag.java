package ma.emsi.khabot.tp4;

import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;

import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class TestPasDeRag {

    public static void main(String[] args) {
        ChatModel model = RagNaif.creerModele();
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        ContentRetriever contentRetriever = RagNaif.creerRecuperateur("rag.pdf", embeddingModel);
        PromptTemplate template = PromptTemplate.from(
                "Est-ce que la requête '{{requete}}' porte sur le RAG (Retrieval Augmented Generation) "
                        + "ou le fine-tuning ? Réponds seulement par 'oui', 'non', ou 'peut-être'.");

        class QueryRouterPourEviterRag implements QueryRouter {
            @Override
            public List<ContentRetriever> route(Query query) {
                String question = template.apply(Map.of("requete", query.text())).text();
                String reponse = model.chat(question);
                if (reponse.toLowerCase(Locale.ROOT).contains("non")) {
                    return Collections.emptyList();
                } else {
                    return Collections.singletonList(contentRetriever);
                }
            }
        }

        RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(new QueryRouterPourEviterRag())
                .build();
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();

        RagNaif.conversationAvec(assistant);
    }
}
