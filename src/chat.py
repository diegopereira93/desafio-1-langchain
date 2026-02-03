"""
Interface CLI Interativa para RAG Chat.

Permite interação contínua com o sistema de busca semântica.
"""

from search import search_prompt

EXIT_COMMANDS = {"sair", "exit", "quit", "q"}


def main():
    """Loop principal de interação com o usuário."""
    print("=" * 60)
    print("🤖 RAG Chat - Pergunte sobre o documento")
    print("=" * 60)
    print("Digite sua pergunta ou 'sair' para encerrar.\n")
    
    # Inicializar chain
    chain = search_prompt()
    
    if not chain:
        print("❌ Não foi possível iniciar o chat.")
        print("   Verifique se o banco está rodando e se o PDF foi ingerido.")
        print("   Execute: docker compose up -d && python src/ingest.py")
        return
    
    print("✅ Sistema inicializado! Pronto para perguntas.\n")
    
    while True:
        try:
            # Capturar input
            pergunta = input("📝 Você: ").strip()
            
            # Verificar comandos de saída
            if pergunta.lower() in EXIT_COMMANDS or not pergunta:
                if not pergunta:
                    continue
                print("\n👋 Até logo!")
                break
            
            # Processar pergunta
            print("🔍 Buscando...\n")
            resposta = chain.invoke(pergunta)
            print(f"🤖 Assistente: {resposta}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrompido pelo usuário. Até logo!")
            break
        except EOFError:
            print("\n\n👋 Fim da entrada. Até logo!")
            break
        except Exception as e:
            print(f"\n❌ Erro ao processar pergunta: {e}\n")


if __name__ == "__main__":
    main()