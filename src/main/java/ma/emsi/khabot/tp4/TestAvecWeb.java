package ma.emsi.khabot.tp4;

import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.rag.query.router.DefaultQueryRouter;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;

import java.util.LinkedHashMap;
import java.util.Map;

public class TestAvecWeb {

    public static void main(String[] args) {
        String cleTavily = RagNaif.lireCle("TAVILY_API_KEY");
        ChatModel model = RagNaif.creerModele();
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        ContentRetriever recuperateurPdf = RagNaif.creerRecuperateur("rag.pdf", embeddingModel);
        WebSearchEngine moteur = TavilyWebSearchEngine.builder()
                .apiKey(cleTavily)
                .build();
        ContentRetriever recuperateurWeb = WebSearchContentRetriever.builder()
                .webSearchEngine(moteur)
                .build();

        QueryRouter queryRouter;
        if (args.length == 1 && "--bonus".equals(args[0])) {
            Map<ContentRetriever, String> descriptions = new LinkedHashMap<>();
            descriptions.put(recuperateurPdf, "Support de cours sur le RAG et le fine-tuning. "
                    + "À utiliser pour les questions de cours sur ces notions. Il ne contient aucune actualité.");
            descriptions.put(recuperateurWeb, "Recherche sur le Web pour les événements récents "
                    + "et les questions qui ne portent pas sur le support de cours.");
            queryRouter = new LanguageModelQueryRouter(model, descriptions);
        } else {
            queryRouter = new DefaultQueryRouter(recuperateurPdf, recuperateurWeb);
        }

        RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();

        RagNaif.conversationAvec(assistant);
    }
}
