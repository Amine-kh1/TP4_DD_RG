package ma.emsi.khabot.tp4;

import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;

import java.util.LinkedHashMap;
import java.util.Map;

public class TestRoutage {

    public static void main(String[] args) {
        ChatModel model = RagNaif.creerModele();
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        ContentRetriever recuperateurRag = RagNaif.creerRecuperateur("rag.pdf", embeddingModel);
        ContentRetriever recuperateurGit = RagNaif.creerRecuperateur("git-cheat-sheet.pdf", embeddingModel);

        Map<ContentRetriever, String> descriptions = new LinkedHashMap<>();
        descriptions.put(recuperateurRag, "Support de cours sur les modèles de langage, le RAG et le fine-tuning.");
        descriptions.put(recuperateurGit, "Aide-mémoire Git sur les commits, les branches et les dépôts distants.");
        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);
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
